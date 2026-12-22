"""SmolVLM behind the study's contract, pooling a representation where it is told to."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast

import huggingface_hub
import PIL.Image
import torch
import torch.nn.functional as F
from PIL.Image import Image
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import AutoModelForImageTextToText, AutoProcessor, PreTrainedModel
from transformers import logging as transformers_logging

from ..types import IGNORE_INDEX, Encoding, PaddingSide, VLMOutput

__all__ = ["Size", "SmolVLM", "SmolVLMProcessor", "build_smolvlm"]

Size = Literal["256M", "500M", "2.2B"]

_CHECKPOINTS: dict[Size, str] = {
    "256M": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "500M": "HuggingFaceTB/SmolVLM-500M-Instruct",
    "2.2B": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
}


def _silence_transformers() -> None:
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    huggingface_hub.utils.disable_progress_bars()


def _disable_cuda_graph_capture_checks() -> None:
    # transformers' cache code probes `is_current_stream_capturing()` during
    # generation; without a CUDA context the probe itself raises. Stubbing it to
    # False keeps CPU-only debugging runnable and is a no-op wherever CUDA exists.
    def not_capturing() -> bool:
        return False

    torch.cuda.is_current_stream_capturing = not_capturing
    torch.cuda.graphs.is_current_stream_capturing = not_capturing


_silence_transformers()
if not torch.cuda.is_available():
    _disable_cuda_graph_capture_checks()


def _attn_implementation() -> str:
    """The fastest attention kernel this machine can actually run.

    FlashAttention-2 is a separate wheel that only builds on Linux, so probe the
    import rather than the OS: a lab machine that never got `flash-attn` installed
    then falls back to PyTorch's SDPA instead of failing at load time.
    """
    if not torch.cuda.is_available():
        return "eager"
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return "sdpa"
    return "flash_attention_2"


class SmolVLMProcessor:
    """Encodes questions and images into SmolVLM's chat prompt, and decodes its answers."""

    def __init__(self, size: Size = "500M") -> None:
        # Without splitting, each image is squared to 512x512 and encoded as a
        # single fixed-length token sequence — one image, one fixed prompt prefix
        # length. `_image_expansion` below relies on that constancy: it measures
        # the expansion once here rather than per sample in `_prompt_lens`.
        self._processor = AutoProcessor.from_pretrained(
            _CHECKPOINTS[size],
            do_image_splitting=False,
        )
        self._image_expansion = self._measure_image_expansion()

    @property
    def pad_token_id(self) -> int:
        """The tokenizer's padding id, or 0 where it declares none."""
        return self._processor.tokenizer.pad_token_id or 0

    def encode(
        self,
        texts: list[str],
        images: list[Image],
        targets: list[str] | None = None,
        *,
        padding_side: PaddingSide = "left",
    ) -> Encoding:
        """Encode questions with their images; `targets` adds labels and prompt lengths."""
        if targets is not None and padding_side != "right":
            raise ValueError(
                "Right padding is required with targets: labels and prompt lengths "
                "assume the prompt is a leading prefix of each row."
            )
        answers: Sequence[str | None] = targets if targets is not None else [None] * len(texts)
        prompts = [
            self._build_prompt(text, answer)
            for text, answer in zip(texts, answers, strict=True)
        ]

        self._processor.tokenizer.padding_side = padding_side
        images_per_sample = [[image] for image in images]
        raw = self._processor(
            text=prompts, images=images_per_sample, return_tensors="pt", padding=True
        )

        encoding: Encoding = {
            "input_ids": raw["input_ids"],
            "attention_mask": raw["attention_mask"],
            "pixel_values": raw["pixel_values"],
        }
        if "pixel_attention_mask" in raw:
            encoding["pixel_attention_mask"] = raw["pixel_attention_mask"]
        if targets is not None:
            prompt_lens = self._prompt_lens(texts, prompts)
            encoding["prompt_lens"] = prompt_lens
            encoding["labels"] = self._mask_labels(
                raw["input_ids"], raw["attention_mask"], prompt_lens
            )
        return encoding

    def decode(self, token_ids: torch.Tensor) -> list[str]:
        """Token ids back to text, without the special tokens."""
        return self._processor.batch_decode(token_ids, skip_special_tokens=True)

    def prompt_layout(self) -> tuple[int, int]:
        """How many prompt tokens come before the question, and how many after it.

        The chat template wraps every question the same way — a fixed head (the turn
        marker and the image) and a fixed tail (the end of the turn and the cue for the
        answer) — so a position counted from the head or from the tail means the same
        token in every prompt, and only the question in between varies in length.
        Measured against the tokenizer rather than counted by hand, for the reason
        `_measure_image_expansion` is: the template is the checkpoint's to define.
        """
        tokenizer = self._processor.tokenizer
        one, other = (
            tokenizer(self._build_prompt(text, None), add_special_tokens=True).input_ids
            for text in ("Is it red?", "Who holds the cup")
        )
        head = next(i for i, (a, b) in enumerate(zip(one, other, strict=False)) if a != b)
        tail = next(
            i for i, (a, b) in enumerate(zip(reversed(one), reversed(other), strict=False))
            if a != b
        )
        return head + self._image_expansion, tail

    def _build_prompt(self, text: str, target: str | None) -> str:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
        ]
        if target is not None:
            messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": target}]}
            )
        return self._processor.apply_chat_template(messages, add_generation_prompt=target is None)

    def _measure_image_expansion(self) -> int:
        """How many tokens one image adds beyond its single `<image>` placeholder.

        Measured once against the real processor, rather than read off its internal
        wrapping-token constants, so this keeps working across transformers versions.
        Valid as a constant only because `do_image_splitting=False` makes every
        image expand to the same length regardless of its content — `_prompt_lens`
        depends on that to reuse this single measurement for every sample.
        """
        dummy_prompt = self._build_prompt("x", None)
        placeholder_len = len(
            self._processor.tokenizer(dummy_prompt, add_special_tokens=True).input_ids
        )
        dummy_image = PIL.Image.new("RGB", (32, 32))
        expanded = self._processor(
            text=[dummy_prompt], images=[[dummy_image]], return_tensors="pt"
        )
        return int(expanded["attention_mask"].sum()) - placeholder_len

    def _prompt_lens(self, texts: list[str], full_prompts: list[str]) -> list[int]:
        tokenizer = self._processor.tokenizer
        prompt_only = [self._build_prompt(text, None) for text in texts]
        text_prompt_ids = tokenizer(prompt_only, add_special_tokens=True).input_ids
        text_full_ids = tokenizer(full_prompts, add_special_tokens=True).input_ids

        lengths: list[int] = []
        for prompt_ids, full_ids in zip(text_prompt_ids, text_full_ids, strict=True):
            if prompt_ids != full_ids[: len(prompt_ids)]:
                raise ValueError(
                    "Prompt tokens changed when the answer was appended — the "
                    "tokenizer is context-sensitive at the prompt/answer boundary.\n"
                    f"  prompt-only : {prompt_ids}\n"
                    f"  full prefix : {full_ids[: len(prompt_ids)]}"
                )
            lengths.append(len(prompt_ids) + self._image_expansion)
        return lengths

    def _mask_labels(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, prompt_lens: list[int]
    ) -> torch.Tensor:
        labels = input_ids.clone()
        for i, prompt_len in enumerate(prompt_lens):
            labels[i, :prompt_len] = IGNORE_INDEX
        labels[attention_mask == 0] = IGNORE_INDEX
        return labels


class SmolVLM(nn.Module):
    """SmolVLM, reporting a pooled representation per sample alongside its loss.

    `layers` names the transformer blocks whose hidden states are read — one, or several
    in the order given — and `positions` the prompt tokens they are read at, counted back
    from the prompt's end: -1 is the last prompt token, the one the reported experiment
    aligns, and -2 the token before it. Which layers and which positions to align is the
    study's central lever, so the model owns it: everything downstream — the alignment
    loss and the stability metrics alike — is defined over the ``(B, L, H)`` stack this
    returns, and none of them gets to choose it. The stack has one slice per site — each
    layer at each position, layer-major — and is there even for a single site, so nothing
    downstream has to branch on how many were asked for. Leave `layers` unset and no
    representation is produced (nor are hidden states even computed).

    `prune` holds attention heads and MLP neurons of the language model at zero (context.md
    §8.6). The masks are buffers, so a pruned model's state dict says what it is missing;
    a model that was never pruned has none, and loads the state dicts it always did.
    """

    _model: PreTrainedModel
    head_mask: torch.Tensor
    neuron_mask: torch.Tensor

    def __init__(
        self,
        size: Size = "500M",
        layers: int | Sequence[int] | None = None,
        positions: Sequence[int] = (-1,),
    ) -> None:
        super().__init__()
        self.layers = _as_layers(layers)
        self.positions = _as_positions(positions)

        # Both are recorded with the run, so both are resolved once here and kept
        # rather than re-derived at the point of recording: `_attn_implementation`
        # probes the machine, and asking it a second time could name a kernel other
        # than the one these weights actually ran under.
        self.checkpoint = _CHECKPOINTS[size]
        self.attn_implementation = _attn_implementation()

        # Weights stay fp32 — they are what the optimizer updates, and an update of
        # relative size ~1e-3 (lr 1e-5 on weights of order 1e-2) is *below* bf16's
        # rounding step, so bf16 master weights would silently discard every step
        # and the model would not learn at all. Speed — and on CUDA, correctness —
        # comes from AMP instead: `_autocast` below casts matmuls to bf16 while the
        # parameters accumulate in fp32. This is the model's own invariant, not
        # something every caller must remember to wrap: FlashAttention-2 (see
        # `_attn_implementation`) flatly refuses fp32 tensors, so a caller that
        # forgot would not just run slow, it would crash outright.
        #
        # The checkpoint declares `model_type: idefics3`, so the concrete class must
        # be resolved from the config, not hard-coded: SmolVLM-256M/500M load as
        # Idefics3ForConditionalGeneration and only SmolVLM2-2.2B as SmolVLM*.
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.checkpoint,
            torch_dtype=torch.float32,
            attn_implementation=self.attn_implementation,
        )

        self._check_layers()

        if torch.cuda.is_available():
            self._model.gradient_checkpointing_enable()
            self._model.config.use_cache = False

    def _check_layers(self) -> None:
        """Reject a layer the model does not have, here rather than at the first forward.

        `hidden_states` is indexed with a plain integer, so an out-of-range layer would
        otherwise surface as an `IndexError` from inside `forward` — after the weights
        are on the GPU and the loaders are built.
        """
        if self.layers is None:
            return
        depth = self.depth
        if out_of_range := [layer for layer in self.layers if not -depth - 1 <= layer <= depth]:
            raise ValueError(
                f"Layers {out_of_range} are outside this model: it has {depth} blocks, so "
                f"hidden states run 0 (the embedding) to {depth} (the last block's output)."
            )
        # Negative indices count from the end, as they do into `hidden_states`, and are
        # resolved here so that `layers` always names each layer by its block number:
        # the representation's layer axis is labelled from it, and a label of -1 would
        # mean a different block in a model of a different depth.
        self.layers = tuple(layer if layer >= 0 else depth + 1 + layer for layer in self.layers)
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"`layers` names the same block twice once resolved: {self.layers}.")

    @property
    def depth(self) -> int:
        """How many transformer blocks the language model has — 32 for SmolVLM-500M.

        Also the index of the last hidden state: `hidden_states[depth]` is the output of
        the final block after the final normalisation, which is the vector the output
        layer reads. Exposed so that a caller who wants that vector can name it by the
        model's own count rather than by a number that is right for one size only.
        """
        return int(self._model.config.get_text_config().num_hidden_layers)

    @property
    def components(self) -> tuple[int, int, int]:
        """The language model's blocks, and the attention heads and MLP neurons in each —
        32, 15 and 2,560 for SmolVLM-500M. A head is a query head: the model shares each
        key-value head among three of them.
        """
        config = self._model.config.get_text_config()
        return self.depth, int(config.num_attention_heads), int(config.intermediate_size)

    @property
    def device(self) -> torch.device:
        """The device the parameters are on."""
        return next(self._model.parameters()).device

    @property
    def output_weight(self) -> torch.Tensor:
        """The output layer's matrix, `(V, H)`: what turns the readout into a score per token.

        The live parameter, for a measurement taken while the model trains (context.md
        §8.5, fourth step). A finished run's is read from its checkpoint instead.
        """
        return self._model.get_output_embeddings().weight

    def prune(self, heads: torch.Tensor, neurons: torch.Tensor) -> None:
        """Hold the language model's components outside the masks at zero, from here on.

        `heads` is `(D, A)` and `neurons` `(D, N)` (`components`), true where one is kept.
        A component's output is multiplied by its mask where the block projects it back —
        the input of `o_proj` and of `down_proj` — so what is dropped reaches nothing, and
        its weights get a gradient of exactly zero: the model computes, and trains, as one
        the component was taken out of. A key-value head goes unused once all the query
        heads that share it are dropped. Nothing is made smaller or faster, which §8.6
        does not ask for.
        """
        if hasattr(self, "head_mask"):
            raise RuntimeError("This model is already pruned.")
        depth, n_heads, n_neurons = self.components
        for name, mask, shape in (("heads", heads, (depth, n_heads)),
                                  ("neurons", neurons, (depth, n_neurons))):
            if tuple(mask.shape) != shape:
                raise ValueError(f"The mask over {name} is {tuple(mask.shape)}, not {shape}.")
        self.register_buffer("head_mask", heads.to(self.device, torch.float32))
        self.register_buffer("neuron_mask", neurons.to(self.device, torch.float32))
        # Read from the buffers at each call, so masks loaded from a checkpoint take effect.
        self._scale_components(lambda i: self.head_mask[i], lambda i: self.neuron_mask[i])

    def _scale_components(
        self,
        heads: Callable[[int], torch.Tensor],
        neurons: Callable[[int], torch.Tensor],
    ) -> list[RemovableHandle]:
        """Multiply each block's head and neuron outputs by a factor apiece, and return the hooks.

        Each callable gives block `i`'s factors: `(A,)` for the whole batch, or `(B, A)` for
        a factor of each row's own.
        """
        def scaled_by(
            factors: Callable[[int], torch.Tensor], block: int
        ) -> Callable[[nn.Module, tuple[torch.Tensor]], torch.Tensor]:
            def hook(_: nn.Module, args: tuple[torch.Tensor]) -> torch.Tensor:
                outputs, factor = args[0], factors(block)
                count = factor.size(-1)
                by_component = outputs.unflatten(-1, (count, -1))
                return (by_component * factor.to(outputs.dtype).view(-1, 1, count, 1)).flatten(-2)
            return hook

        blocks = cast(Any, self._model).model.text_model.layers
        return [
            handle
            for i, block in enumerate(blocks)
            for handle in (
                block.self_attn.o_proj.register_forward_pre_hook(scaled_by(heads, i)),
                block.mlp.down_proj.register_forward_pre_hook(scaled_by(neurons, i)),
            )
        ]

    def component_gradients(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        *,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """How fast each question's loss moves with each component — `(B, D, A)` and `(B, D, N)`.

        The derivative of one question's language-model loss — the mean over its supervised
        tokens, as a batch of that question alone would score it — with respect to a factor
        on the component's output, taken at 1, the model as it is (context.md §8.6). The one
        factor covers every position, so the positions are summed here, signs and all; the
        caller takes the absolute value question by question. Each row has factors of its
        own, which is what keeps the questions of a batch apart in one backward pass.

        Call it in evaluation mode. In training mode gradient checkpointing would run the
        blocks again on the way back, after the factors are gone.
        """
        depth, n_heads, n_neurons = self.components
        rows = input_ids.size(0)
        with torch.enable_grad():
            heads = torch.ones(depth, rows, n_heads, device=self.device, requires_grad=True)
            neurons = torch.ones(depth, rows, n_neurons, device=self.device, requires_grad=True)
            handles = self._scale_components(lambda i: heads[i], lambda i: neurons[i])
            try:
                with self._autocast():
                    logits = self._model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pixel_values=pixel_values,
                        pixel_attention_mask=pixel_attention_mask,
                    ).logits
            finally:
                for handle in handles:
                    handle.remove()
            # Position t predicts token t + 1, as the model's own loss aligns them.
            targets = labels[:, 1:]
            per_token = F.cross_entropy(
                logits[:, :-1].float().transpose(1, 2), targets,
                ignore_index=IGNORE_INDEX, reduction="none",
            )
            per_question = per_token.sum(dim=1) / (targets != IGNORE_INDEX).sum(dim=1)
            by_head, by_neuron = torch.autograd.grad(per_question.sum(), (heads, neurons))
        return by_head.transpose(0, 1), by_neuron.transpose(0, 1)

    def _autocast(self) -> torch.autocast:
        """bf16 autocast on CUDA, a transparent no-op on CPU.

        Applied here rather than left to the caller, so `forward` and `generate`
        are dtype-safe on their own — train4all's `BaseTrainer` already wraps every
        call it makes in its own autocast, and nesting two bf16-on-CUDA contexts is
        a no-op, so this changes nothing for it. What it fixes is every *other*
        caller (`scripts/generate.py`, a REPL, a future script) that calls this
        model directly and has no autocast of its own.
        """
        return torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=torch.cuda.is_available()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        prompt_lens: list[int] | None = None,
        **_: Any,
    ) -> VLMOutput:
        """The loss, and the pooled representation when `layers` and `prompt_lens` are set."""
        with self._autocast():
            out = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                labels=labels,
                output_hidden_states=self.layers is not None,
            )
        representation = None
        if self.layers is not None and prompt_lens is not None:
            representation = torch.stack(
                [
                    self._pool(out.hidden_states[layer], prompt_lens, position)
                    for layer in self.layers
                    for position in self.positions
                ],
                dim=1,
            )
        return VLMOutput(loss=out.loss, representation=representation)

    @staticmethod
    def _pool(
        hidden_states: torch.Tensor, prompt_lens: list[int], position: int = -1
    ) -> torch.Tensor:
        """The hidden state `position` back from each row's prompt end — (B, T, H) → (B, H).

        -1 is the last prompt token. Rows are right-padded behind their answers, so the
        prompt's end is `prompt_lens`, not the row's.
        """
        rows = torch.arange(len(prompt_lens), device=hidden_states.device)
        at = torch.tensor(prompt_lens, device=hidden_states.device) + position
        return hidden_states[rows, at]

    def readout_from_site(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        *,
        prompt_lens: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The constrained layer's hidden state, and the vector the output layer reads,
        with the graph running from the first to the second — `(B, T, H)` and `(B, H)`.

        `representation` cannot serve here. Its layer axis holds one pooled *copy* per
        constrained layer, and those copies are siblings rather than parent and child: the
        last layer's copy is not computed from the sixteenth's, so nothing can be
        differentiated between them. This hands back the interior instead. It exists for
        one measurement — pulling the output layer's directions back to the constrained
        site (context.md §A.4).

        The site is returned unpooled because a gradient with respect to one row cannot be
        asked for from that row alone: the differentiation target has to be the tensor
        autograd knows, so the caller takes the row it wants out of the gradient.
        """
        if self.layers is None:
            raise ValueError(
                "No constrained layer to differentiate towards: build the model with one, "
                "e.g. build_smolvlm('500M', layers=16)."
            )
        hidden_states, readout = self.readout_from_layers(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            prompt_lens=prompt_lens,
        )
        return hidden_states[self.layers[0]], readout

    def readout_from_layers(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        *,
        prompt_lens: list[int],
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Every hidden state, and the vector the output layer reads, with the graph
        running from each of the first to the second — `depth + 1` of `(B, T, H)`, and
        `(B, H)`.

        Indexed as `hidden_states` is: element `l` is block `l`'s output, and element 0
        the embedding. All of them come from one forward, so one backward from the
        readout reaches every layer and every position at once — which is what lets the
        dependence be mapped (context.md §8.5) at the cost of measuring it at one site.

        The readout is pooled, at the last prompt token, because it is an output rather
        than a target. It comes from the last hidden state, which is what the output layer
        is applied to — after the final normalisation, not before.
        """
        with self._autocast():
            out = self._model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                output_hidden_states=True,
            )
        return tuple(out.hidden_states), self._pool(out.hidden_states[-1], prompt_lens)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Greedy continuations of the prompts, as token ids that begin with the prompt."""
        with self._autocast():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                # Greedy: argmax at every step, neither sampled nor searched. The
                # score is exact match against a single gold answer, so sampling
                # would put a coin flip between the weights and the metric, and beam
                # search would answer with a search over sequences rather than with
                # the model itself. Both are pinned rather than inherited because a
                # checkpoint ships its own generation_config.json, which overrides
                # the library defaults and can silently turn either one on.
                do_sample=False,
                num_beams=1,
                use_cache=True,
                **kwargs,
            )
        return cast(torch.Tensor, output_ids)


def _as_layers(layers: int | Sequence[int] | None) -> tuple[int, ...] | None:
    """One layer, or several, as the tuple the rest of the class reads.

    A bare `int` is still the ordinary case and stays spellable as one. The order given
    is kept: it is the order of the representation's layer axis, and so the order every
    per-layer metric and the saved tensor are labelled in.
    """
    if layers is None:
        return None
    if isinstance(layers, int):
        return (layers,)
    chosen = tuple(layers)
    if not chosen:
        raise ValueError("`layers` is empty; pass None to run without a representation.")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"`layers` repeats a layer: {chosen}.")
    return chosen


def _as_positions(positions: Sequence[int]) -> tuple[int, ...]:
    """The prompt positions to read, as offsets back from the prompt's end.

    Offsets rather than indices, because a prompt's length varies with its question and
    its tail does not: -1 is the same token of the chat template in every prompt, and an
    index is not. Zero and above would point past the prompt, into the answer.
    """
    chosen = tuple(positions)
    if not chosen:
        raise ValueError("`positions` is empty; the last prompt token is (-1,).")
    if any(position >= 0 for position in chosen):
        raise ValueError(f"`positions` count back from the prompt's end: {chosen}.")
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"`positions` repeats a position: {chosen}.")
    return chosen


def build_smolvlm(
    size: Size = "500M",
    layers: int | Sequence[int] | None = None,
    positions: Sequence[int] = (-1,),
) -> tuple[SmolVLM, SmolVLMProcessor]:
    """A SmolVLM of `size` reading `layers` at `positions`, and its processor."""
    return SmolVLM(size, layers=layers, positions=positions), SmolVLMProcessor(size)
