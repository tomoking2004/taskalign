"""Differentiating the readout with respect to the constrained site.

Two measurements need the same backward pass and differ only in what they keep of it.
context.md §A.4's second stage asks *where* the answer directions land at the site, and
keeps the mean direction. Its third stage asks *how far* the readout moves when the site
does, and keeps the length. Both live here so the two cannot disagree about which layer,
which position, or which prompts they are talking about.

**The second stage's subspace is also what §8.5's third and fourth steps align inside.**
The third pulls back a baseline's answer directions the same way, and confines the
alignment of the runs at its seed to the result (`answer_subspace`). The fourth pulls back
a run's own, again and again while it trains (`answer_tracker`). Only the prompts move:
the subspace becomes part of training, so it is averaged over the validation split rather
than the report set. The answer rows stay §A.4's — the report set's answer vocabulary — because
§8.5 chose the width so that the 32 directions the relative sensitivity averages over and
the 32 pulled back to build the subspace are the same ones. A vocabulary taken from the
validation split instead (1,469 answers, 1,985 rows) gives a `U_32` whose principal
cosines with §A.4's average 0.80 on the base model's output layer, so they would not be.
What the vocabulary brings in is which answers exist, not the answer to any question.

**One backward per direction, and the `H x H` Jacobian is never formed.** A vector-Jacobian
product is all either measurement wants, and the graph is retained only while directions
remain.

**The same backward reaches every layer.** The readout's gradient with respect to one
hidden state costs a backward pass, and the pass visits every earlier hidden state on its
way — so asking for all of them at once (`vjp_everywhere`, context.md §8.5) costs what
asking for the site alone does.

**The row taken is the site's own.** The gradient comes back for every position, but the
alignment loss touched one — the last prompt token — and the readout for a prompt depends
on that prompt's rows alone, so each row of the returned gradient is that prompt's own
`J^T u` rather than a sum over the batch.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from train4all.utils import empty_cuda_cache

from ..config import cfg
from ..data import build_gqa_dataloader
from ..models import SmolVLM, SmolVLMProcessor
from ..training import Tracker
from ..types import VLMProcessor
from ..utils import load_json
from .experiment import ARMS, MODEL, SEEDS, Arm, constrained_layer, trained_model
from .subspaces import answer_token_rows, output_basis

__all__ = [
    "answer_subspace",
    "answer_tracker",
    "jacobian_batches",
    "load_for_jacobian",
    "orthonormal",
    "pull_back",
    "sensitivities",
    "site",
    "vjp_at_site",
    "vjp_everywhere",
]


def site(seeds: Sequence[int] = SEEDS, variant: str = "") -> tuple[int, int]:
    """The layer the runs at `seeds` constrained, and the width of its vector.

    Refused if they disagree: runs constraining different layers are not one
    experiment, and there would be no single site to differentiate towards.
    """
    sites = {constrained_layer(arm, seed, variant) for arm in ARMS for seed in seeds}
    if len(sites) != 1:
        raise SystemExit(f"The runs constrained different sites ({sorted(sites)}).")
    return sites.pop()


def load_for_jacobian(
    arm: Arm, seed: int, layer: int, device: str, variant: str = ""
) -> tuple[SmolVLM, torch.Tensor, str]:
    """One run's trained model, ready to differentiate, and its output layer.

    The model reads the one layer being differentiated towards, which is what lets
    `readout_from_site` know which hidden state is the site.
    """
    vlm, trained = trained_model(arm, seed, (layer,), device, variant)
    return vlm, trained.output_weight, trained.output_layer


def jacobian_batches(
    processor: VLMProcessor,
    prompts: int,
    batch_size: int,
    questions: Path = cfg.gqa.testdev_questions,
) -> list[dict[str, Any]]:
    """The batches to differentiate against, on the device, kept in memory.

    The leading `prompts` questions of a split — the report set unless told otherwise.
    Held rather than re-read per run: every model is differentiated against exactly the
    same inputs, which is what makes their readings comparable.
    """
    loader: DataLoader[Any] = build_gqa_dataloader(
        questions,
        images_dir=cfg.gqa.images,
        processor=processor,
        batch_size=batch_size,
        with_labels=True,
        limit=prompts,
        num_workers=0,
    )
    return [
        {
            key: value.to(cfg.device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        for batch in loader
    ]


def vjp_at_site(
    vlm: SmolVLM, batch: dict[str, Any], directions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One batch's gradients at the site, and the two lengths they have to be read against.

    Returns `(B, m, H)` gradients — prompt by prompt, direction by direction — beside the
    norm of each prompt's site vector and of its readout. A gradient on its own is not
    comparable across the arms: it says how far the readout moves per unit of movement at
    the site, in whatever units those two happen to have, and alignment is free to have
    changed either. The caller divides.
    """
    prompt_lens = batch["prompt_lens"]
    with torch.enable_grad():
        hidden, readout = vlm.readout_from_site(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"],
            pixel_attention_mask=batch.get("pixel_attention_mask"),
            prompt_lens=prompt_lens,
        )
        rows = torch.arange(len(prompt_lens), device=hidden.device)
        last = torch.tensor(prompt_lens, device=hidden.device) - 1
        grads = []
        for j in range(directions.size(1)):
            direction = directions[:, j].to(readout.device, readout.dtype)
            grad, = torch.autograd.grad(
                readout,
                hidden,
                grad_outputs=direction.repeat(len(prompt_lens), 1),
                retain_graph=j + 1 < directions.size(1),
            )
            grads.append(grad[rows, last].float().cpu())
        # Detached before leaving the graph's scope. A norm taken on `readout` while it
        # still tracks gradients keeps the whole forward alive through the returned
        # tensor, and a caller that holds one per batch holds every batch's graph.
        site_norm = hidden[rows, last].detach().float().norm(dim=-1).cpu()
        readout_norm = readout.detach().float().norm(dim=-1).cpu()
    return torch.stack(grads, dim=1), site_norm, readout_norm


def pull_back(
    vlm: SmolVLM, batches: list[dict[str, Any]], directions: torch.Tensor
) -> torch.Tensor:
    """Every direction carried from the output layer back to the site — `(H, m)` in, `(H, m)` out.

    The mean over prompts of each direction's gradient at the site. What is kept is the
    direction of that mean; §A.4's third stage keeps its length instead, from the same
    backward pass.
    """
    pulled = torch.zeros_like(directions)
    counted = 0
    for batch in batches:
        grads, _, _ = vjp_at_site(vlm, batch, directions)
        pulled += grads.sum(dim=0).T
        counted += grads.size(0)
    return pulled / counted


def orthonormal(pulled: torch.Tensor) -> torch.Tensor:
    """An orthonormal basis for the pulled-back directions, `(H, m)`.

    Taken once at the widest `m` and sliced for the narrower ones: a reduced QR builds its
    columns in order, so the leading `m` of it are exactly what QR of the leading `m`
    columns would give. The order is the answer rows' own — their leading principal
    directions — which is the order the first stage swept.
    """
    q, _ = torch.linalg.qr(pulled)
    return q.contiguous()


def _report_answer_rows() -> torch.Tensor:
    """The output-layer rows of the report set's answers (722): §A.4's, and §8.5's."""
    testdev = load_json(cfg.gqa.testdev_questions)
    return answer_token_rows({entry["answer"] for entry in testdev.values()}, MODEL)


def _subspace_batches(prompts: int, batch_size: int) -> list[dict[str, Any]]:
    """The validation split's leading prompts, which §8.5's subspaces are averaged over."""
    return jacobian_batches(SmolVLMProcessor(), prompts, batch_size, cfg.gqa.val_questions)


def _pulled_basis(
    vlm: SmolVLM,
    weight: torch.Tensor,
    rows: torch.Tensor,
    batches: list[dict[str, Any]],
    m: int,
) -> torch.Tensor:
    """`J(U_m)` of a model whose output layer is `weight`, on the CPU."""
    return orthonormal(pull_back(vlm, batches, output_basis(weight, rows, m))).cpu()


def answer_subspace(
    arm: Arm, seed: int, variant: str, m: int, prompts: int, batch_size: int
) -> torch.Tensor:
    """`J(U_m)` of one run, pulled back over the validation split's leading prompts, on the CPU.

    §A.4's second stage, on the run's own output layer and at the site it constrained,
    with the prompts moved off the report set (see the module docstring). §8.5's third
    step aligns inside this subspace of its seed's baseline, and measures it again on
    the aligned run's weights to see whether it moved; the fourth measures it on a
    tracked run's weights, to see whether the tracking kept up.
    """
    layer, _ = constrained_layer(arm, seed, variant)
    vlm, weight, _ = load_for_jacobian(arm, seed, layer, cfg.device, variant)
    basis = _pulled_basis(
        vlm, weight, _report_answer_rows(), _subspace_batches(prompts, batch_size), m
    )
    del vlm
    empty_cuda_cache()
    return basis


def answer_tracker(m: int, prompts: int, batch_size: int) -> Tracker:
    """What measures `J(U_m)` of a model while it trains (context.md §8.5, fourth step).

    The same measurement as `answer_subspace` — the same prompts, answer rows and width —
    taken on the model as the trainer hands it over rather than on a checkpoint, with its
    output layer as it stands at that step. The prompts and rows are read once, here, and
    every measurement reuses them: the step asks that measurements differ by the weights
    alone.
    """
    rows = _report_answer_rows()
    batches = _subspace_batches(prompts, batch_size)

    def measure(vlm: SmolVLM) -> torch.Tensor:
        weight = vlm.output_weight.detach().float().cpu()
        basis = _pulled_basis(vlm, weight, rows, batches, m)
        empty_cuda_cache()
        return basis

    return Tracker(
        measure, m, f"J(U_{m}) of the run's own weights, "
                    f"over the first {prompts} questions of val_balanced",
    )


def sensitivities(
    vlm: SmolVLM,
    batches: list[dict[str, Any]],
    directions: torch.Tensor,
    prefixes: Sequence[int],
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Per-prompt relative sensitivities `(P, m)`, and the mean pulled direction at each prefix.

    §A.4's third stage: each prompt's gradient length scaled by its own two lengths,
    `|J^T u| * |h| / |r|`. The second return is the second stage's own quantity
    accumulated prompt by prompt and kept at every prefix in `prefixes`, so its
    convergence can be read from the same backward passes rather than assumed.
    """
    per_prompt: list[torch.Tensor] = []
    running: dict[int, torch.Tensor] = {}
    total = torch.zeros_like(directions)
    seen = 0
    for batch in batches:
        grads, site_norm, readout_norm = vjp_at_site(vlm, batch, directions)
        # grads is (B, m, H); scale each prompt's row by its own two lengths.
        scale = (site_norm / readout_norm).unsqueeze(1)
        per_prompt.append(grads.norm(dim=-1) * scale)
        for row in range(grads.size(0)):
            total += grads[row].T
            seen += 1
            if seen in prefixes:
                running[seen] = (total / seen).clone()
    return torch.cat(per_prompt), running


def vjp_everywhere(
    vlm: SmolVLM, batch: dict[str, Any], directions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One batch's gradient lengths at every block's output and every position.

    Returns `(B, m, L, T)` lengths — prompt, direction, block, position, with block `l`
    at index `l - 1` — beside the `(B, L, T)` norms of the hidden states themselves and
    the norm of each prompt's readout. `vjp_at_site` returns the gradient vector because
    one of its callers wants its bearing; over every layer and position only the length
    is kept, since a vector apiece would be the model's width times larger and nothing
    reads it. A position past a prompt's end has no path to that prompt's readout — the
    attention is causal — and comes back as zero.
    """
    prompt_lens = batch["prompt_lens"]
    with torch.enable_grad():
        hidden_states, readout = vlm.readout_from_layers(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"],
            pixel_attention_mask=batch.get("pixel_attention_mask"),
            prompt_lens=prompt_lens,
        )
        blocks = hidden_states[1:]
        lengths = []
        for j in range(directions.size(1)):
            direction = directions[:, j].to(readout.device, readout.dtype)
            grads = torch.autograd.grad(
                readout,
                blocks,
                grad_outputs=direction.repeat(len(prompt_lens), 1),
                retain_graph=j + 1 < directions.size(1),
            )
            lengths.append(torch.stack([g.float().norm(dim=-1) for g in grads], dim=1).cpu())
        # Detached before leaving the graph's scope, for the reason `vjp_at_site` gives.
        hidden_norm = torch.stack(
            [h.detach().float().norm(dim=-1) for h in blocks], dim=1
        ).cpu()
        readout_norm = readout.detach().float().norm(dim=-1).cpu()
    return torch.stack(lengths, dim=1), hidden_norm, readout_norm
