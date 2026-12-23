"""The experiment the study reports, and how to read back what it left behind.

The main results rest on nine runs — three arms at three seeds, filed under one
timestamp. Naming them here means the scripts cannot drift apart about which experiment
is being reported, and pointing them all at a later one is a single edit.

One question reads further. The robustness measurement (context.md §8.1) left its
direction undecided at three seeds, so two more were fixed in advance and trained as a
batch of their own; it alone reads all five. The two batches are told apart by seed —
a seed fixes the initialisation and the batch order, not the day the run happened — so
every reader below finds a run's batch from its seed unless it is told otherwise.

A third set retakes the first two (context.md §8, the opening): the three arms at all five
seeds, trained by one job in one version of the code and filed under the variant
`retake`. The analyses behind §4.4, §5 and §A.1–§A.4 and §A.6 read whichever set they
are told to (`RunSet`), and file what they measure under its name, so a retake never
writes over the files the presented numbers rest on. The same job trains §8.5's third
step beside it — the proposal and the ablation aligned inside a fixed answer subspace,
under the variant `direction` — which is compared with the retake's baseline and proposal.
§8.5's fourth step is a job of its own: the three arms under the variant `tracked`, each
measuring its answer subspace again while it trains. The proposal it sets them against,
aligned inside a fixed subspace, is the third step's, read where that job left it
(`outside_trial`). §8.6's job, on the pruned model, files its runs under the share of the
model they keep (`kept_variant`), the whole model's among them.

The readers below are the only door onto a run's files. Going through them keeps the
layout of a snapshot in one place, and lets the check that the runs line up row for row
happen on every read instead of being remembered by each caller.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, NamedTuple

import torch

from ..config import cfg
from ..models import SmolVLM, build_smolvlm
from ..training import ARMS, Arm
from ..utils import load_json

__all__ = [
    "ADDED_SEEDS",
    "ADDED_TIMESTAMP",
    "ARMS",
    "CHECKPOINT_NAME",
    "DIRECTION",
    "DIRECTION_ARMS",
    "KEPT_SHARES",
    "LAYER_VARIANTS",
    "MODEL",
    "PRUNED_SHARE",
    "RELOCATED",
    "RELOCATED_ARMS",
    "REPORTED_RUNS",
    "RETAKE",
    "RETAKE_RUNS",
    "RETAKE_SEEDS",
    "ROBUSTNESS_RUNS",
    "ROBUSTNESS_SEEDS",
    "SEEDS",
    "STRENGTH_VARIANTS",
    "SWEEP_SEEDS",
    "TIMESTAMP",
    "TRACKED",
    "TRACKED_ARMS",
    "TRIAL_SEEDS",
    "UNPRUNED",
    "Arm",
    "RunSet",
    "Weights",
    "active_seeds",
    "align_subspace",
    "analysis_path",
    "batch_of",
    "checkpoint_path",
    "chosen_runs",
    "constrained_layer",
    "constrained_positions",
    "eval_report",
    "finished_timestamp",
    "kept_variant",
    "outside_trial",
    "predictions",
    "reported_accuracy",
    "representations",
    "require_checkpoints",
    "run_config",
    "run_id",
    "run_ids",
    "tracked_subspaces",
    "tracking_reads",
    "trained_model",
    "training_batches",
    "training_duration",
    "weights",
]

TIMESTAMP        = "20260829-134859"
SEEDS            = (42, 43, 44)
# The two seeds §8.1 adds, and the batch they were trained in. The timestamp is the one
# `train.py` prints when it starts. Left empty, it means the batch has not been trained,
# and reading one of these seeds is then refused rather than guessed.
ADDED_TIMESTAMP  = "20261105-162351"
ADDED_SEEDS      = (45, 46)
# The five the robustness measurement reports. The main results keep to `SEEDS`.
ROBUSTNESS_SEEDS = SEEDS + ADDED_SEEDS
# The base checkpoint the reported runs were trained from. Asserted here rather than read
# back, so the analyses need no checkpoint on disk to know it — `weights` checks it against
# whatever a checkpoint *does* record, and stays silent where nothing was recorded.
MODEL            = "HuggingFaceTB/SmolVLM-500M-Instruct"
# `trainer.test(..., use_best=True)` scored the runs with this checkpoint, so this is the
# one whose weights belong beside the reported numbers.
CHECKPOINT_NAME  = "best.pth"

# The runs beyond the reported experiment, by the variant name their directories carry
# (`scripts/sweep.py` writes them). A variant changes one setting of the reported
# proposal: the layer aligned (context.md §A.5), the alignment weight (§8.4), or the
# prompt position aligned (§8.5, second step). The first two run at one seed, to see a
# curve's shape; the relocation runs both aligned arms at the reported seeds, because its
# verdict is an interval against the baseline, which no position reaches and so needs no
# retraining. No timestamp is written here for them — `finished_timestamp` finds it.
LAYER_VARIANTS    = ("layer8", "layer24")
STRENGTH_VARIANTS = ("lambda0.03", "lambda0.3", "lambda1.0")
SWEEP_SEEDS       = (42,)
RELOCATED         = "relocated"
RELOCATED_ARMS: tuple[Arm, ...] = ("proposal", "ablation")

# The job context.md §8 opens with: the retake of the reported arms at five seeds, and
# §8.5's third step, whose two arms align inside the answer subspace their seed's retake
# baseline pulls back (`taskalign.analysis.jacobian.answer_subspace`).
RETAKE            = "retake"
RETAKE_SEEDS      = (42, 43, 44, 45, 46)
DIRECTION         = "direction"
DIRECTION_ARMS: tuple[Arm, ...] = ("proposal", "ablation")
# §8.5's fourth step, at the same seeds: the three arms measuring the answer subspace
# again while they train — the aligned two aligning inside it, the baseline recording it.
# The proposal fixed in a subspace it is read against is the third step's, not trained
# again (2026-12-14): the step's values are not for the paper.
TRACKED           = "tracked"
TRACKED_ARMS: tuple[Arm, ...] = ARMS
# §8.6: the shares of the language model's components kept, each tried with one baseline at
# the sweeps' seed (`limit`), and the one the arms are trained at (`compress`). The share was
# fixed after those baselines were read and before the pruned model was aligned (2026-12-23):
# of the shares tried, the largest at which the answer leans on the site clearly harder than
# the whole model's does at any seed. The whole model is trained under a variant of its own
# rather than read from the retake, because a report's numbers come from one version of the
# training code.
KEPT_SHARES       = (0.75, 0.5, 0.25, 0.125)
PRUNED_SHARE      = 0.5
UNPRUNED          = "kept100"
# A trial of a job (`cfg.debug`) trains, and reads, this many of its seeds: the fewest a
# paired difference can be taken over (`active_seeds`).
TRIAL_SEEDS       = 2


class RunSet(NamedTuple):
    """Runs read together as one experiment: every arm at each of `seeds`, under `variant`.

    `name` says which experiment it is, and where its analyses are filed
    (`analysis_path`): the reported one keeps the files the document cites, and any
    other gets a folder of its own beside them.
    """

    name: str
    variant: str
    seeds: tuple[int, ...]


# The reported experiment as §5 reads it, as §A.6 reads it (with §8.1's two seeds), and
# its retake, which reads all five from one job.
REPORTED_RUNS   = RunSet("reported", "", SEEDS)
ROBUSTNESS_RUNS = RunSet("reported", "", ROBUSTNESS_SEEDS)
RETAKE_RUNS     = RunSet(RETAKE, RETAKE, RETAKE_SEEDS)


def kept_variant(share: float) -> str:
    """The variant name of the runs that keep `share` of the components: 0.125 is `kept12.5`."""
    return f"kept{100 * share:g}"


def active_seeds(seeds: tuple[int, ...]) -> tuple[int, ...]:
    """The seeds of `seeds` this process trains or reads: all, or a trial's first few."""
    return seeds[:TRIAL_SEEDS] if cfg.debug else seeds


@contextmanager
def outside_trial() -> Iterator[None]:
    """Read the runs a real job trained, even inside a trial (`cfg.debug`).

    For the runs a job reads and does not train — §8.5's fourth step reads the third
    step's fixed proposals. A trial has no `*_debug` stand-in for them, and a stand-in
    would miss the point: the trial is there to show that the analyses read these very
    runs before the job spends days training. They are only read.
    """
    trial = os.environ.pop("TASKALIGN_DEBUG", None)
    try:
        yield
    finally:
        if trial is not None:
            os.environ["TASKALIGN_DEBUG"] = trial


def tracking_reads(variant: str) -> AbstractContextManager[None]:
    """How §8.5's fourth step reads a variant's runs.

    The third step's fixed proposals (`DIRECTION`) are read as that job left them, even
    in a trial (`outside_trial`). The step's own runs are read as usual: a trial's
    `*_debug` runs in a trial, the job's in the job.
    """
    return outside_trial() if variant == DIRECTION else nullcontext()


def chosen_runs(description: str | None, reported: RunSet = REPORTED_RUNS) -> RunSet:
    """The run set an analysis was asked to read: `reported` unless `retake` is named.

    `reported` is the set the analysis reads in the document — §5's three seeds, or the
    five of §A.6 — and is the default so that running a script bare reproduces the
    numbers the document cites. A trial (`cfg.debug`) reads the seeds it trained.
    """
    parser = argparse.ArgumentParser(description=(description or "").split("\n\n")[0])
    parser.add_argument(
        "runs", nargs="?", choices=(reported.name, RETAKE), default=reported.name,
        help="which runs to read (default: the reported ones)",
    )
    runs = reported if parser.parse_args().runs == reported.name else RETAKE_RUNS
    return runs._replace(seeds=active_seeds(runs.seeds))


def run_id(arm: Arm, seed: int, variant: str = "", timestamp: str | None = None) -> str:
    """The directory name one run left behind.

    `variant` names runs other than the reported ones — a sweep's alignment weight or
    layer, or the retake of the reported configuration — and is empty for the runs the
    study reports. `timestamp` says which experiment: a sweep is filed under its own,
    and its runs are still comparable to the reported ones because a seed fixes the
    initialisation and the batch order, not the day the run happened. Left out, it is
    the batch that trained the seed
    (`batch_of`) — or, for a variant, the one run of it that finished
    (`finished_timestamp`). A trial (`cfg.debug`) reads the `*_debug` runs instead.

    Composed here rather than shared with `training.run`, which spells the same name for
    the directory it is about to write. The two look like one convention duplicated, but
    they state different facts: that one is what this checkout writes next, and this one
    is what already sits on disk — which has to stay readable after the writing side
    changes, because the runs written under the old spelling do not rename themselves. A
    shared builder would also have to live in the machinery, and the machinery names no
    experiment, while `arm`, `seed` and `variant` are the experiment's own vocabulary.
    """
    if timestamp is None:
        timestamp = _finished(variant, arm, seed) if variant else batch_of(seed)
    parts = (timestamp, variant, arm, f"seed{seed}", "debug" if cfg.debug else "")
    return "_".join(part for part in parts if part)


def run_ids(runs: RunSet) -> dict[str, str]:
    """Every run of a set, `arm/seed` to the directory it is read from.

    Filed with each analysis of the set, so a result names the runs it came from — which
    one timestamp cannot do for a set whose arms were trained by different stages.
    """
    return {
        f"{arm}/{seed}": run_id(arm, seed, runs.variant) for arm in ARMS for seed in runs.seeds
    }


def _finished(variant: str, arm: Arm, seed: int) -> str:
    if (stamp := finished_timestamp(variant, arm, seed)) is None:
        raise SystemExit(f"{variant} {arm} seed {seed} has not finished training.")
    return stamp


def batch_of(seed: int) -> str:
    """The timestamp of the batch that trained a seed of the study's own experiment."""
    if seed in SEEDS:
        return TIMESTAMP
    if seed not in ADDED_SEEDS:
        raise SystemExit(
            f"Seed {seed} is in neither batch ({SEEDS} under {TIMESTAMP}, "
            f"{ADDED_SEEDS} under ADDED_TIMESTAMP)."
        )
    if not ADDED_TIMESTAMP:
        raise SystemExit(
            f"Seed {seed} belongs to the batch §8.1 adds, and ADDED_TIMESTAMP in "
            f"taskalign/analysis/experiment.py is still empty. Put there the timestamp "
            f"scripts/train.py printed when it trained seeds {ADDED_SEEDS}."
        )
    return ADDED_TIMESTAMP


def finished_timestamp(variant: str, arm: Arm, seed: int) -> str | None:
    """The timestamp a variant's run was filed under, or `None` if it has not finished.

    Found from the snapshots rather than written into a script after each sweep: a sweep
    names its runs by variant, arm and seed, so the one finished snapshot carrying those
    three *is* the record of when it ran, and a chain of jobs can train a variant and
    read it back without anyone editing a constant in between. Finished means the final
    evaluation was written; a run that died earlier left a directory and no result, and
    is not a run. Two finished runs of one variant are refused, since nothing says which
    of them a number should come from.
    """
    suffix = f"_{variant}_{arm}_seed{seed}" + ("_debug" if cfg.debug else "")
    finished = sorted(
        path.name.removesuffix(suffix)
        for path in cfg.snapshots_root.glob(f"*{suffix}")
        if (path / "metrics" / "eval.json").exists()
    )
    if len(finished) > 1:
        raise SystemExit(
            f"{variant} {arm} seed {seed} finished more than once ({', '.join(finished)}). "
            f"Remove the snapshots that are not the run to report."
        )
    return finished[0] if finished else None


def _snapshot(arm: Arm, seed: int, variant: str = "", timestamp: str | None = None) -> Path:
    return cfg.snapshots_root / run_id(arm, seed, variant, timestamp)


_order: tuple[list[str], list[str]] | None = None


def representations(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> tuple[torch.Tensor, list[str], list[str]]:
    """A run's saved testdev representations, with the signature and id of each row.

    Every run evaluated testdev in the same order, so a row means the same question in
    all of them. That is checked here rather than assumed: the arms are compared row by row,
    and an order that differed would compare different questions without saying so. The
    check spans variants too, which is what lets a sweep's runs be read beside the
    reported ones.
    """
    global _order
    saved = torch.load(
        _snapshot(arm, seed, variant, timestamp) / "metrics" / "representations.pt",
        weights_only=False,
    )
    # `(N, L, H)` over the constrained layers; the study constrains one, and that is the
    # layer every analysis reads.
    features = saved["representations"][:, 0, :]
    signatures, question_ids = saved["signatures"], saved["question_ids"]
    if _order is None:
        _order = (signatures, question_ids)
    elif (signatures, question_ids) != _order:
        raise SystemExit(
            f"{run_id(arm, seed, variant, timestamp)}: testdev is in a different order "
            f"from the first run read, so its rows do not line up with the others'."
        )
    return features, signatures, question_ids


def constrained_layer(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> tuple[int, int]:
    """Which layer a run constrained, and how wide that layer's vector is.

    `representations` drops the layer axis, because the study constrains one layer and
    every analysis reads it. Its *identity* is what this returns instead: the document
    names the layer in every claim it makes, and a reader with the checkout has nowhere
    else to confirm it — the trainer wrote it into the checkpoint, and the checkpoints
    do not travel. Runs that constrained more than one are refused rather than reported
    by their first, since nothing downstream would know which layer it had been handed.
    """
    saved = torch.load(
        _snapshot(arm, seed, variant, timestamp) / "metrics" / "representations.pt",
        weights_only=False,
    )
    layers = list(saved["layers"])
    if len(layers) != 1:
        raise SystemExit(
            f"{run_id(arm, seed, variant, timestamp)}: constrained {len(layers)} layers "
            f"({layers}), but the study's analyses all read a single one."
        )
    return int(layers[0]), int(saved["representations"].size(-1))


def constrained_positions(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> tuple[int, ...]:
    """Which prompt positions a run aligned, counted back from the prompt's end.

    The last prompt token, `(-1,)`, for every run trained before the position became a
    setting: those runs recorded none, and there was nowhere else to align. Read from
    the run's report rather than from its saved representations, which a run aligned at
    several positions does not carry in its snapshot.
    """
    recorded = eval_report(arm, seed, variant, timestamp)["config"].get("positions")
    return tuple(recorded or (-1,))


def predictions(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> dict[str, str]:
    """What a run answered, by question id."""
    filed = load_json(_snapshot(arm, seed, variant, timestamp) / "metrics" / "predictions.json")
    return {entry["questionId"]: entry["prediction"] for entry in filed}


def eval_report(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> dict[str, Any]:
    """Everything a run's final evaluation recorded: its identity, the batch-averaged
    test metrics, the official GQA scores, and the epoch-level representation geometry.
    """
    return load_json(_snapshot(arm, seed, variant, timestamp) / "metrics" / "eval.json")


def align_subspace(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> torch.Tensor:
    """The fixed `(H, m)` basis a run aligned inside, as the run saved it.

    Only a run of context.md §8.5's third step has one: the subspace its seed's baseline
    pulled back, which the run was handed before it trained and kept beside its results.
    """
    path = _snapshot(arm, seed, variant, timestamp) / "metrics" / "subspace.pt"
    if not path.exists():
        raise SystemExit(f"{run_id(arm, seed, variant, timestamp)} aligned no fixed subspace.")
    return torch.load(path, weights_only=False)["basis"]


def tracked_subspaces(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> dict[str, Any]:
    """The subspaces a run measured while it trained, as the run saved them.

    Only a run of context.md §8.5's fourth step has them: `steps`, the training step each
    was measured at; `bases`, `(K, H, m)`; `cosines`, the mean principal cosine of each
    after the first with the one before it; `seconds`, how long each measurement took;
    and the tracker's `dim`, `every` and `source`.
    """
    path = _snapshot(arm, seed, variant, timestamp) / "metrics" / "tracked_subspaces.pt"
    if not path.exists():
        raise SystemExit(f"{run_id(arm, seed, variant, timestamp)} tracked no subspace.")
    return torch.load(path, weights_only=False)


def run_config(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> dict[str, Any]:
    """The arguments a run's trainer was constructed with — its `config.json`.

    Distinct from `eval_report`, which records what the run *was* and what it *measured*.
    Settings the trainer was merely handed live only here: the batch size, in particular,
    which decides the value a collapsed alignment loss would take.
    """
    return load_json(_snapshot(arm, seed, variant, timestamp) / "config.json")


def reported_accuracy(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> float:
    """The accuracy the official GQA evaluator gave the run, as a percentage."""
    return eval_report(arm, seed, variant, timestamp)["official_gqa"]["accuracy"]


def training_batches(arm: Arm, seed: int, variant: str = "", timestamp: str | None = None) -> int:
    """How many batches the training phase actually stepped through.

    Counted from the recorded steps rather than derived from the dataset size, because
    what an epoch comes to is the sampler's to decide — it draws by signature, and the
    count is the one thing that says how many draws that came to.
    """
    steps = load_json(_snapshot(arm, seed, variant, timestamp) / "metrics" / "step_metrics.json")
    return len(next(iter(steps.values()))["train"])


_DURATION = re.compile(r"Training completed\. Duration: (\d+):(\d\d):(\d\d)")


def training_duration(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> timedelta:
    """How long the run's training phase took, as its own log recorded it.

    Read from the log rather than timed again: this is a fact about the machine that
    ran it, and that machine is not the one reading this back.
    """
    log = (_snapshot(arm, seed, variant, timestamp) / "log.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    if not (m := _DURATION.search(log)):
        raise SystemExit(
            f"{run_id(arm, seed, variant, timestamp)}: no training duration in log.txt."
        )
    hours, minutes, seconds = (int(g) for g in m.groups())
    return timedelta(hours=hours, minutes=minutes, seconds=seconds)


# The output layer under either of the two names a small language model files it under.
# Which one a checkpoint uses is recorded rather than assumed: tied to the input embedding
# the two are the same matrix, untied they are not, and reading the wrong one is silent.
_OUTPUT_LAYER = (("lm_head.weight", "lm_head"), ("embed_tokens.weight", "tied embedding"))


@dataclass(frozen=True)
class Weights:
    """What a run's checkpoint holds that an analysis asks of it.

    Both products of one read: a 6GB blob is not opened twice to answer two questions
    about the same run.
    """

    parameters: dict[str, torch.Tensor]
    """The VLM's own state dict, keyed as `SmolVLM` names its parameters."""
    output_weight: torch.Tensor
    """The output layer's matrix, `(V, H)`, in float32."""
    output_layer: str
    """Which key it was read from, and what kind of layer that key is."""


def checkpoint_path(
    arm: Arm, seed: int, variant: str = "", timestamp: str | None = None
) -> Path:
    """Where a run's weights sit — the first root that actually holds them.

    The one reader here that does not go to a snapshot. Snapshots exclude the checkpoints
    because those are nearly all of a run's bytes, so the weights exist only on the
    machine that trained the run — or on a copy carried over from it, which is why every
    root in `cfg.run_roots` is probed rather than the local one alone. A run found
    nowhere resolves under `runs_root`, so the caller's error names the place a fresh
    run would have put it.
    """
    relative = Path(run_id(arm, seed, variant, timestamp)) / "checkpoints" / CHECKPOINT_NAME
    for root in cfg.run_roots:
        if (root / relative).exists():
            return root / relative
    return cfg.runs_root / relative


def require_checkpoints(
    seeds: Sequence[int] = SEEDS,
    variant: str = "",
    timestamp: str | None = None,
    arms: Sequence[Arm] = ARMS,
) -> None:
    """Fail before the first measurement rather than after the last one.

    Every run is needed for the comparison to mean anything, and what follows a missing
    checkpoint takes long enough that finding out at the end would cost the whole pass.
    `seeds` are the ones about to be measured, each of `arms` at every one.
    """
    missing = [
        checkpoint_path(arm, seed, variant, timestamp)
        for arm in arms
        for seed in seeds
        if not checkpoint_path(arm, seed, variant, timestamp).exists()
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(arms) * len(seeds)} checkpoints are missing:\n"
            + "\n".join(f"  {path}" for path in missing)
            + "\n\nThese are excluded from the snapshots by design, so they exist only on "
              "the machine that ran the training. Nothing here can be measured without them."
        )


def weights(
    arm: Arm,
    seed: int,
    variant: str = "",
    timestamp: str | None = None,
    *,
    model: str | None = None,
) -> Weights:
    """A run's trained parameters, and the output layer picked out of them.

    train4all files one state dict per registered model, keyed under `models` by the name
    it was registered with — and the study's trainer registers two, the VLM and the learned
    temperature. Which of them is the language model is settled by looking for the output
    layer rather than by naming it: a name spelled here as well as in the trainer is a name
    that can be renamed in one place only. A checkpoint that *is* a bare state dict is
    accepted too — this reads weights that already exist, and a checkpoint older than the
    code reading it is the ordinary case.

    `model` is the base checkpoint the caller assumes these weights were trained from. When
    the run recorded one — the reported runs did — the two are checked against each other;
    for a run trained before the trainer recorded it, nothing is checked and nothing is
    guessed.
    """
    path = checkpoint_path(arm, seed, variant, timestamp)
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist. Checkpoints are excluded from the snapshots by "
            f"design, so they are only on the machine that ran the training."
        )
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise SystemExit(f"{path}: expected a dict, found {type(blob).__name__}.")

    recorded = _recorded_model(blob)
    if model is not None and recorded is not None and recorded != model:
        raise SystemExit(f"{path}: trained on {recorded}, but the caller assumes {model}.")

    states = _state_dicts(blob, path)
    for suffix, kind in _OUTPUT_LAYER:
        hits = [(name, key) for name, state in states.items() for key in state
                if key.endswith(suffix)]
        if len(hits) > 1:  # the text tower's, not the vision tower's
            hits = [hit for hit in hits if "text" in hit[1]] or hits
        if len(hits) == 1:
            name, key = hits[0]
            return Weights(
                parameters=states[name],
                output_weight=states[name][key].detach().float(),
                output_layer=f"{kind} ({name}.{key})" if name else f"{kind} ({key})",
            )
    raise SystemExit(
        f"{path}: found neither an lm_head nor an embedding to use as the output layer.\n"
        f"  models: {sorted(states)}"
    )


def trained_model(
    arm: Arm,
    seed: int,
    layers: int | Sequence[int],
    device: str,
    variant: str = "",
    timestamp: str | None = None,
) -> tuple[SmolVLM, Weights]:
    """One run's model, rebuilt from its checkpoint and reading the layers asked for.

    The weights are returned beside the model because they are already in hand: an
    analysis that also wants the output layer should not open the 6GB blob a second time
    to get it. Evaluation mode, because what is being measured is the network as it
    answers rather than as it trains — and because the model turns gradient checkpointing
    on for CUDA, which the layers apply only while training.

    `layers` is the caller's, not the run's: the run constrained one layer, and an
    analysis may read that one, or that one beside another, without changing which it
    was. The base checkpoint is asserted against what the run recorded (`MODEL`). A run
    trained pruned (context.md §8.6) carries its masks among its parameters, and comes back
    pruned the same way.
    """
    trained = weights(arm, seed, variant, timestamp, model=MODEL)
    vlm, _ = build_smolvlm("500M", layers=layers)
    if "head_mask" in trained.parameters:
        vlm.prune(trained.parameters["head_mask"], trained.parameters["neuron_mask"])
    vlm.load_state_dict(trained.parameters)
    return vlm.to(device).eval(), trained


def _state_dicts(blob: dict[str, Any], path: Path) -> dict[str, dict[str, torch.Tensor]]:
    """Every parameter mapping in a checkpoint, by the name it is filed under.

    A bare `state_dict()` has no name of its own and comes back under the empty one.
    """
    def holds_tensors(value: Any) -> bool:
        return isinstance(value, dict) and any(
            isinstance(v, torch.Tensor) for v in value.values()
        )

    models = blob.get("models")
    if isinstance(models, dict):
        found = {name: state for name, state in models.items() if holds_tensors(state)}
        if found:
            return found
    for key in ("model", "model_state_dict", "state_dict"):
        if holds_tensors(blob.get(key)):
            return {"": blob[key]}
    if holds_tensors(blob):
        return {"": blob}
    raise SystemExit(f"{path}: no parameters found. Top-level keys: {sorted(blob)[:20]}")


def _recorded_model(blob: dict[str, Any]) -> str | None:
    """The base checkpoint a run was trained from, if the trainer filed it under `extras`.

    Every batch from the reported nine on did — the layer sweep and the added seeds
    with them; the two earlier batches were trained before the trainer recorded it, so
    for them this is `None`.
    """
    extras = blob.get("extras")
    recorded = extras.get("checkpoint") if isinstance(extras, dict) else None
    return recorded if isinstance(recorded, str) else None


def analysis_path(script: str, runs: RunSet = REPORTED_RUNS) -> Path:
    """Where an analysis files its measurements: `analyses/`, under its own name.

    Derived from the script rather than spelled out in it, so one analysis can only ever
    produce the one file that carries its name. A run set other than the reported one
    files under a folder of its name, and a trial (`cfg.debug`) under `debug/`, so
    neither can write over a file the document cites.
    """
    folder = cfg.analyses_root / "debug" if cfg.debug else cfg.analyses_root
    if runs.name != REPORTED_RUNS.name:
        folder /= runs.name
    return folder / f"{Path(script).stem.replace('_', '-')}.json"
