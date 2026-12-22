"""The study's trainer: the three arms, and the objective that tells them apart."""

from __future__ import annotations

import random
import time
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple, get_args

import torch
from schedulefree import RAdamScheduleFree
from train4all import BaseTrainer, Phase
from train4all.utils import package_versions

from ..data import Batch
from ..pairwise import mean_principal_cosine
from ..types import IGNORE_INDEX, VLM, VLMProcessor
from ..utils import save_json
from .logit_scale import INIT_SCALE, LogitScale
from .losses import supervised_contrastive_loss
from .metrics import MAX_STABILITY_SAMPLES, Evaluator

__all__ = ["ARMS", "Arm", "Pruning", "Subspace", "Tracker", "Trainer"]

Arm = Literal["baseline", "proposal", "ablation"]

# The study's independent variable, in the order it is run and reported. Derived from the
# type rather than restated, so the arms cannot differ between the trainer that checks
# them, the script that runs them and the analyses that read them back.
ARMS: tuple[Arm, ...] = get_args(Arm)


class Subspace(NamedTuple):
    """A fixed subspace the alignment is confined to, and where it was taken from.

    `basis` is `(H, m)` with orthonormal columns; the alignment loss then sees `basis^T h`
    in place of `h` (context.md §8.5, third step). `source` names what produced it, so a
    run's record says which weights its subspace came from.
    """

    basis: torch.Tensor
    source: str

    def describe(self) -> dict[str, Any]:
        """What a run's records say of it: its width, and where it was taken from."""
        return {"dim": self.basis.size(1), "source": self.source}


class Pruning(NamedTuple):
    """Which of the language model's components a run keeps (context.md §8.6).

    `heads` is `(D, A)` and `neurons` `(D, N)`, true where one is kept; `keep` is the share
    asked for, before rounding to whole components, and `source` says what chose them. The
    model is pruned before the trainer sees it (`run_training`); the trainer only records it.
    """

    heads: torch.Tensor
    neurons: torch.Tensor
    keep: float
    source: str

    def describe(self) -> dict[str, Any]:
        """What a run's records say of it: the share, the components kept per block, and why."""
        return {
            "keep": self.keep,
            "heads_per_block": self.heads.sum(dim=1).unique().tolist(),
            "neurons_per_block": self.neurons.sum(dim=1).unique().tolist(),
            "source": self.source,
        }


class Tracker(NamedTuple):
    """How the subspace is measured again while the run trains (context.md §8.5, fourth step).

    `measure` is handed the model with the weights the optimizer evaluates in place, in
    evaluation mode, and returns an `(H, width)` orthonormal basis on the CPU. It is
    handed in rather than built here: what it measures (the answer directions pulled back
    to the site) belongs to the analyses, which read this package and so cannot be read
    by it. `source` says what `measure` measures, for the run's record.
    """

    measure: Callable[[VLM], torch.Tensor]
    width: int
    source: str

    def describe(self, every: int) -> dict[str, Any]:
        """What a run's records say of it: its width, how often, and what it measures."""
        return {"dim": self.width, "every": every, "source": self.source}


class Trainer(BaseTrainer):
    """Trains a VLM on GQA, optionally aligning same-task internal representations.

    ``arm`` selects one of the study's three conditions, and is the *only* knob that
    separates them — data, grouping and schedule are held identical, so any difference
    in results traces to the alignment term alone:

    ``"baseline"``
        Alignment off. The language-modelling loss alone.
    ``"proposal"``
        Supervised-contrastive alignment over operator-sequence task signatures, so
        same-program samples attract. Our method.
    ``"ablation"``
        The same loss at the same ``align_weight``, over the same class and
        positive-pair counts, but with the pairing decorrelated from the program —
        separating our signal from a generic contrastive-regularisation effect.

    ``align_weight`` is the magnitude of that auxiliary term; ``"baseline"`` pins it to
    zero whatever is passed, so the three arms differ by ``arm`` and nothing else.
    ``align_subspace`` confines the term to a fixed subspace of the representation (see
    `_project`); left out, it reads the whole vector, as the reported experiment does.
    ``track_subspace`` measures the subspace again from the run's own weights instead,
    every ``track_every`` training steps (see `_track`): the aligned arms align inside the
    latest, and the baseline records them. ``pruning`` says which components were kept in
    the model handed over, for the run's report.

    Every measured metric comes from :class:`~taskalign.training.Evaluator`. What this class
    adds are the terms of the objective it assembled — ``lm_loss``, ``align_loss`` and
    the learned ``temperature`` — which no other object is in a position to report;
    nothing about the model is measured here, save the tracked subspace, and that by the
    tracker handed in.

    The trainer holds no schedule: every pass a run makes — training, the held-in
    overfitting check, validation, and the final evaluation — is a
    :class:`~train4all.Phase` handed to ``train()`` or ``test()`` by the caller (see
    :func:`~taskalign.training.run_training`). The final report is written for whichever
    pass ``test()`` ran, under whatever name the caller gave it.
    """

    def __init__(
        self,
        vlm: VLM,
        processor: VLMProcessor,
        *,
        arm: Arm = "baseline",
        align_weight: float = 0.1,
        init_scale: float = INIT_SCALE,
        align_subspace: Subspace | None = None,
        track_subspace: Tracker | None = None,
        track_every: int = 500,
        pruning: Pruning | None = None,
        # evaluation
        gqa_questions_path: Path | str | None = None,
        gqa_choices_path: Path | str | None = None,
        max_stability_samples: int = MAX_STABILITY_SAMPLES,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # `Arm` is a type-only Literal, so a misspelt arm would otherwise fall through
        # to the proposal settings and be *recorded* under the misspelling — the arm is
        # this study's independent variable, and it may not be assigned by accident.
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}.")
        if align_subspace is not None and track_subspace is not None:
            raise ValueError("A run aligns inside a fixed subspace or a tracked one, not both.")
        if track_every < 1:
            raise ValueError(f"track_every must be a positive step count, got {track_every}.")

        self.vlm            = vlm
        self.processor      = processor
        self.arm            = arm
        self.align_weight   = 0.0 if arm == "baseline" else align_weight
        self.align_pairing  = "shuffled" if arm == "ablation" else "signature"
        self.align_subspace = align_subspace
        self.track_subspace = track_subspace
        self.track_every    = track_every
        self.pruning        = pruning
        self.logit_scale    = LogitScale(init_scale=init_scale)
        self._basis: torch.Tensor | None = None  # the subspace's basis, on the model's device
        # Training steps taken over the whole run: the step `train4all` hands a hook
        # restarts with each epoch, and the tracker is paced across epochs.
        self._steps_trained = 0
        # What the tracker measured, in order: the training step, the basis, the mean
        # principal cosine with the basis before it (none for the first), and the seconds.
        self._tracked: list[tuple[int, torch.Tensor, float | None, float]] = []

        self._evaluator = Evaluator(
            vlm,
            processor,
            gqa_questions_path=gqa_questions_path,
            gqa_choices_path=gqa_choices_path,
            max_stability_samples=max_stability_samples,
            seed=self.seed or 0,
        )

        # This constructor's own *experimental* arguments — the ones that decide what is
        # learned — which `BaseTrainer` does not see and so does not record. Only
        # arguments: `config.json` stays a constructor call, and what is derived from one
        # (`align_pairing`) or belongs to another object (`vlm`'s layers) is not one.
        # `seed` is absent because `BaseTrainer` already records it whenever it differs
        # from the constructor default, which every run does. The evaluation arguments
        # above are absent for the opposite reason: they say where the answer key is and
        # how much of it to read, and no choice among them changes the run.
        # `align_subspace` and `track_subspace` are absent although they change the run:
        # one is a tensor and the other a function, which `config.json` cannot hold and
        # stay a constructor call. The run keeps the bases beside its results instead
        # (`on_phase_end`), and its report names their width and source. `track_every`
        # is a number, and is recorded where there is a tracker for it to pace. `pruning`
        # holds tensors too, and the report names what it kept.
        self.update_config({
            "arm": self.arm,
            "align_weight": self.align_weight,
            "init_scale": init_scale,
        } | ({"track_every": track_every} if track_subspace is not None else {}))

        # Which library versions decide what this model does. `BaseTrainer` reports as
        # far as a training framework can know on its own — the machine and the PyTorch
        # stack — and the rest is the project's to declare: the model and its prompt
        # construction (`transformers`), the loop and its metric averaging
        # (`train4all`), and the optimizer (`schedulefree`). `flash-attn` is asked for
        # precisely because it is usually *absent*, and that absence is what sends
        # attention down the SDPA path the checkpoint's extras then record.
        self.update_env_summary(
            package_versions("transformers", "train4all", "schedulefree", "flash-attn")
        )

    # ── train4all interface ───────────────────────────────────────────────────

    def setup(self) -> None:
        """Register the model and the learned temperature, and the optimizer for both."""
        self.set_models({"vlm": self.vlm, "logit_scale": self.logit_scale})
        # The class, not an instance: the parameters and the rate are both things
        # `BaseTrainer` already holds, and it supplies them itself.
        self.set_optimizer(RAdamScheduleFree)

    def compute_loss(self, batch: Batch) -> torch.Tensor:
        """The language-model loss, plus the weighted alignment term in the aligned arms."""
        output = self.vlm(**batch)
        loss, representation = output["loss"], output["representation"]
        if loss is None:
            raise ValueError("Model returned no loss; ensure `labels` are in the batch.")
        if representation is None:
            raise ValueError(
                "Every step measures the representation, so the model must expose one: "
                "build it with a layer, e.g. build_smolvlm('500M', layers=16)."
            )
        # Cache this forward's representation so the metric pass can reuse it rather
        # than pay for a second forward.
        self.set_cache("representation", representation.detach())

        # Whatever this returns is reported as `loss` — in *every* phase, evaluation
        # included, since BaseTrainer computes it under no-grad to score val and test too.
        # Fold the auxiliary term in and that number stops meaning the same thing in each
        # arm: baseline reports a language-modelling loss and the other two report it plus
        # a contrastive term, so an arm carrying a larger auxiliary loss looks like a worse
        # language model when it may be an identical one. Both terms are cached separately
        # for `compute_metrics`, which reports `lm_loss` — the only one of them that is the
        # same quantity in all three arms, and therefore the only one they may be compared
        # on. The returned objective is unchanged: it is what the optimizer must see.
        self.set_cache("lm_loss", loss.detach())
        if not self.align_weight:
            return loss
        align_loss = self._alignment_loss(representation, batch)
        self.set_cache("align_loss", align_loss.detach())
        return loss + self.align_weight * align_loss

    def compute_metrics(self, batch: Batch) -> dict[str, float]:
        """The objective's terms, the temperature, and what the evaluator measures."""
        # `BaseTrainer` puts its own `loss` first and insertion order is what the tables
        # and exports are read in, so the terms it decomposes into follow it directly:
        # `lm_loss` exists to be told apart from `loss`, and cannot be from a distance.
        metrics = self._evaluator.measure(
            batch, self.get_cache("representation"), training=self.training
        )
        return self._losses() | self._temperature() | metrics

    def get_batch_weight(self, batch: Batch) -> int:
        """A batch's weight in a metric average: its count of supervised tokens."""
        # The model's loss is a mean over the supervised tokens, so metric averaging (and
        # gradient accumulation) must weight each batch by that same denominator — not by
        # its sample count, which the prompt and image tokens are absent from.
        return int((batch["labels"] != IGNORE_INDEX).sum())

    # ── lifecycle hooks ───────────────────────────────────────────────────────

    def on_set_training_mode(self, training: bool) -> None:
        """Switch the optimizer's parameter view along with the mode."""
        # RAdamScheduleFree keeps separate train/eval parameter views; evaluation
        # must read the averaged weights, so the two switch in lockstep.
        if isinstance(self._optimizer, RAdamScheduleFree):
            (self._optimizer.train if training else self._optimizer.eval)()

    def on_phase_start(self, epoch: int | None, phase: Phase) -> None:
        """Clear what the evaluator has accumulated."""
        # Every phase scores itself from a clean slate — the evaluator accumulates
        # predictions and representations for `report`, and one phase's must never be
        # weighed into the next's.
        self._evaluator.reset()

    def on_step_start(self, step: int | None, batch: Batch, phase: Phase) -> None:
        """Measure the tracked subspace at training step 1, then every `track_every` steps."""
        if not phase.training:
            return
        self._steps_trained += 1
        if self.track_subspace is None or (self._steps_trained - 1) % self.track_every:
            return
        self._track(self._steps_trained)

    def on_phase_end(
        self, epoch: int | None, phase: Phase, metrics: dict[str, float]
    ) -> None:
        """After training, keep the tracked bases; after the final evaluation, save its
        outputs and report, and snapshot the run.
        """
        # Written when the training pass ends, so the epoch's snapshot carries them and
        # the final one does too.
        if phase.training and self._tracked:
            self._save_tracked()
        # What marks the final evaluation is that it belongs to no epoch: `test()` runs
        # its phase outside the loop and hands this hook `None`, where every pass
        # `train()` makes carries the epoch it ran in. Keying on the *name* instead
        # would tie the report to one spelling of it — and the name is the caller's to
        # choose, so a pass renamed after the split it measures would silently stop
        # reporting.
        if epoch is not None:
            return

        # Persist predictions so any arm can be scored offline with the official
        # evaluator and compared across runs.
        self._evaluator.save_predictions(self.get_metrics_path("predictions"))
        # The subspace the alignment was confined to, if any: what the run was handed is
        # part of what the run was, and its checkpoint — the other place it could live —
        # does not travel with the snapshot.
        if self.align_subspace is not None:
            torch.save(
                {"basis": self.align_subspace.basis.cpu(), "source": self.align_subspace.source},
                self.get_metrics_path("subspace").with_suffix(".pt"),
            )
        # And the representations themselves — the object of the whole study, and what
        # every later question about the geometry has to be asked of.
        self._evaluator.save_representations(
            self.get_metrics_path("representations").with_suffix(".pt")
        )
        report = self._evaluator.report()
        for name, scores in report.items():
            self.print_dict_tree(scores, header=f"📋 {name}")

        # Carry the run's identity and headline metrics into the report so the comparison
        # reads one self-describing file per run. The *seed* belongs to that identity as
        # squarely as the arm does — `run_dir` is the caller's to name, so the report
        # cannot lean on it. So does the phase: which split these numbers came from
        # is the caller's choice, and a report that did not name it would be a column of
        # scores with no split attached. What the trainer ran is what the report says it ran.
        path = self.get_metrics_path("eval")
        save_json(
            {
                "config": {
                    "arm": self.arm,
                    "seed": self.seed,
                    "align_weight": self.align_weight,
                    "align_pairing": self.align_pairing,
                    # Where the alignment was applied. The saved representations say
                    # so too, but a run aligned at several positions saves a stack too
                    # large to travel with its snapshot, and its report still has to
                    # say what it was.
                    "layers": list(self.vlm.layers or ()),
                    "positions": list(self.vlm.positions),
                    # The width of the fixed subspace aligned inside, and whose it was;
                    # `None` for the whole vector.
                    "align_subspace": (
                        None if self.align_subspace is None else self.align_subspace.describe()
                    ),
                    # The subspace measured again while training, how often, and of what;
                    # `None` where nothing was.
                    "track_subspace": (
                        None if self.track_subspace is None
                        else self.track_subspace.describe(self.track_every)
                    ),
                    # The components of the language model kept, and what chose them;
                    # `None` for the whole model.
                    "pruning": None if self.pruning is None else self.pruning.describe(),
                    "phase": phase.name,
                },
                "test_metrics": metrics,
                **report,
            },
            path,
        )
        self.print(f"📄 Test report saved: {path.name}")

        # The one pass `train()`'s per-epoch mirror never sees: `test()` runs outside
        # the loop, so a snapshot left to that mirror would hold every epoch's metrics
        # and none of the files just written above — which are what the run exists to
        # produce.
        self.snapshot_run()

    # ── internals ─────────────────────────────────────────────────────────────

    def _alignment_loss(self, representation: torch.Tensor, batch: Batch) -> torch.Tensor:
        """Supervised-contrastive loss over same-task representations, `(B, L, H)` in.

        Each constrained site — a layer at a position — is scored on its own and the
        scores averaged, so a site is asked to separate signatures *within itself* — the
        claim the hypothesis makes of every site it is applied to. Concatenating the
        layers into one long vector would instead ask a single question of the stack, and
        answer it mostly in whichever layer has the largest norm; the residual stream
        grows through depth, so that layer is knowable in advance and it is not the one
        anybody chose.

        The temperature is shared across sites: it is the strength of the constraint,
        and holding it common is what makes the per-site terms commensurable enough to
        average. Averaging (not summing) also keeps `align_weight` meaning the same thing
        whether one site is constrained or six.
        """
        labels = self._pair_labels(batch["task_signatures"], batch["question_ids"])
        logit_scale = self.logit_scale()
        per_site = torch.stack([
            supervised_contrastive_loss(self._project(site), labels, logit_scale)
            for site in representation.unbind(dim=1)
        ])
        return per_site.mean()

    def _project(self, representation: torch.Tensor) -> torch.Tensor:
        """What the alignment loss sees of one site: `h`, or its coordinates `basis^T h`.

        The reported experiment constrains the *raw* hidden state (no learnable head), so
        a rise in separation is attributable to `h` itself and the hypothesis stays
        falsifiable (context.md §3.3). §8.5's third step confines the loss to the
        directions that move the answer, and keeps that property by holding the basis
        fixed: nothing here is learned, so the loss cannot be met by moving a projection
        instead of the representation. The fourth step's basis is replaced as training goes,
        but by measuring the model (`_track`), never by the loss's gradient, so the same
        holds between two measurements. The coordinates are not normalised here — the loss
        normalises what it is given, so it sees only their direction within the subspace.

        Taken in float32 with autocast off, as `pairwise_cosine` takes its Gram matrix:
        under bf16 the coordinates would keep two or three digits, and the loss scales
        their cosines by its logit scale before a logsumexp.
        """
        if self.align_subspace is None and self.track_subspace is None:
            return representation
        if self._basis is None:
            if self.align_subspace is None:
                raise RuntimeError("The tracked subspace is measured at the first training "
                                   "step, and no step has started.")
            self._basis = self.align_subspace.basis.to(representation.device, torch.float32)
        with torch.autocast(representation.device.type, enabled=False):
            return representation.float() @ self._basis

    def _track(self, step: int) -> None:
        """Measure the subspace on the weights as they stand, and align inside it from here on.

        §8.5's fourth step measures on the weights the optimizer evaluates — schedule-free
        keeps them apart from the ones it steps — because those are the weights the run is
        reported and measured on afterwards; at the first step, before any update, they
        are the pretrained ones. The model goes to evaluation mode for it, as the
        measurement of a trained run does, and both come back as they were before the
        step goes on. The stepped weights are copied aside and put back rather than
        recomputed: the optimizer switches between its two sets by interpolating, which
        rounds, and 59 switches would leave 59 roundings in the weights. The random state
        is put back too. So measuring changes nothing the step goes on with: in the
        baseline, which only records, the run trains as one that does not measure. The
        basis replaces the one the loss aligned in; where nothing is aligned
        (`align_weight` 0), it is only recorded.
        """
        assert self.track_subspace is not None
        schedule_free = isinstance(self._optimizer, RAdamScheduleFree)
        stepped = (
            [p for group in self._optimizer.param_groups for p in group["params"]]
            if schedule_free else []
        )
        kept = [p.detach().to("cpu", copy=True) for p in stepped]
        was_training = self.vlm.training
        devices = [self.vlm.device] if self.vlm.device.type == "cuda" else []
        started = time.perf_counter()
        self.vlm.eval()
        if schedule_free:
            self._optimizer.eval()
        try:
            with torch.random.fork_rng(devices=devices):
                basis = self.track_subspace.measure(self.vlm).float().cpu()
        finally:
            if schedule_free:
                self._optimizer.train()
                with torch.no_grad():
                    for parameter, value in zip(stepped, kept, strict=True):
                        parameter.copy_(value)
            self.vlm.train(was_training)
        seconds = time.perf_counter() - started
        if basis.size(1) != self.track_subspace.width:
            raise ValueError(f"The tracker measured a basis {basis.size(1)} wide, "
                             f"not {self.track_subspace.width}.")

        cosine = mean_principal_cosine(self._tracked[-1][1], basis) if self._tracked else None
        self._tracked.append((step, basis, cosine, seconds))
        self._basis = basis.to(self.vlm.device, torch.float32)
        moved = "" if cosine is None else f", mean principal cosine with the last {cosine:.4f}"
        peak = (f", peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f}GB"
                if devices else "")
        self.print(f"🧭 Subspace measured at step {step} in {seconds:.1f}s{moved}{peak}")

    def _save_tracked(self) -> None:
        """Every tracked basis, when it was measured, and how far it moved from the last."""
        assert self.track_subspace is not None
        steps, bases, cosines, seconds = zip(*self._tracked, strict=True)
        # Ahead of anything else the run writes there: the training pass ends before the
        # first file that would have made the folder.
        path = self.get_metrics_path("tracked_subspaces").with_suffix(".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "steps": list(steps),
                "bases": torch.stack(bases),
                # One fewer than the bases, the first having nothing before it: what
                # §8.5 reads the subspace's movement from.
                "cosines": list(cosines[1:]),
                "seconds": list(seconds),
                **self.track_subspace.describe(self.track_every),
            },
            path,
        )

    def _pair_labels(self, signatures: list[str], question_ids: list[str]) -> list[str]:
        """Labels defining the contrastive positives — the sole knob the arms vary.

        The ablation permutes the batch's signatures rather than inventing labels, so
        the class histogram (and with it the positive-pair count) is preserved exactly
        while the pairing is decorrelated from the program. Seeding the permutation on
        the question ids keeps it deterministic per batch, and therefore reproducible.
        """
        if self.align_pairing == "signature":
            return signatures
        seed = zlib.crc32("".join(question_ids).encode()) ^ (self.seed or 0)
        shuffled = list(signatures)
        random.Random(seed).shuffle(shuffled)
        return shuffled

    def _losses(self) -> dict[str, float]:
        """The objective's terms, reported apart.

        `loss` is the objective, and in the aligned arms the objective is not the language
        model's loss — see `compute_loss`. `lm_loss` is, in all three, so it is what the
        arms are compared on; `align_loss` is the auxiliary term before `align_weight`
        scales it, and only exists where there is one.
        """
        losses = {"lm_loss": float(self.get_cache("lm_loss"))}
        if self.align_weight:
            losses["align_loss"] = float(self.get_cache("align_loss"))
        return losses

    def _temperature(self) -> dict[str, float]:
        # Only meaningful while aligning: the temperature is learned through the
        # contrastive term, and stays at its init otherwise.
        return {"temperature": float(self.logit_scale.temperature)} if self.align_weight else {}
