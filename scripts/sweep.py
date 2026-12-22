"""Vary one setting the reported experiment fixed, so a single point becomes a curve.

The study measured one configuration: alignment weight 0.1, on layer 16, at the last
prompt token. Everything it concludes is therefore about that point. This runs the
neighbouring ones, one setting at a time:

    python scripts/sweep.py strength    alignment weight 0.03, 0.3 and 1.0 (context.md §8.4)
    python scripts/sweep.py layer       layer 8 and layer 24 (§A.5)
    python scripts/sweep.py position    the position the map chose (§8.5, second step)
    python scripts/sweep.py direction   the answer directions alone (§8.5, third step)
    python scripts/sweep.py retake      the rest of the reported arms again, at five seeds (§8)
    python scripts/sweep.py track       the answer directions, tracked (§8.5, fourth step)
    python scripts/sweep.py limit       the baseline, pruned further and further (§8.6)
    python scripts/sweep.py compress    the arms on the model pruned to its limit (§8.6)

Never two at once — a curve mixing two changed settings has two explanations and settles
neither.

`strength` and `layer` ask what the shape of a curve is, so they run the signature-labelled
arm at one seed: the shape is visible at one seed, and three seeds at every point costs
three times the GPU hours to sharpen intervals nobody reads until the shape says where to
look. Two points are already measured and are deliberately absent: weight 0 *is* the
baseline arm, and weight 0.1 *is* the reported proposal.

`position` asks for a verdict instead — whether the answer leans on the new site less,
and whether that is the labels' doing — so it runs both aligned arms at the reported
seeds. Where to align is not written in this file. `probe_dependence_map.py reported`
chose it from the baseline's map by a rule fixed beforehand, and this trains what that
wrote. Its baseline is the reported one, which context.md §8 has since ruled out: the
step is to be trained again after `direction` and `retake`, with a baseline of its own.

`direction` and `retake` are the one job context.md §8 opens with, in two stages.
`direction` trains, seed by seed, the baseline and the proposal as reported, then the
proposal and the ablation aligned inside the answer subspace `J(U_32)` of that seed's
baseline (§8.5, third step) — so each seed's baseline finishes before the runs that need
its subspace start. The subspace is pulled back once per seed, in a process of its own,
and kept beside the baseline's weights; each run aligned inside it keeps a copy with its
results. `retake` then trains the reported ablation at the same seeds, which completes the
reported experiment again from one job, at five seeds (§8).

`track` is the job of §8.5's fourth step. Seed by seed, it trains the baseline, measuring
its answer subspace every 500 steps and recording it, and then the proposal and the
ablation that measure their own subspace every 500 steps and align inside the latest.
Nothing waits on another run: each pulls its subspace back from its own weights. The
measuring is the analyses' (`answer_tracker`), and the trainer calls it
(`Trainer._track`). The proposal fixed in a subspace, which the step reads beside them,
is the third step's and is not trained here (§8.5, 2026-12-14).

`limit` and `compress` are the job of §8.6, in two stages. `limit` trains the baseline at
one seed with the whole model and with each share of its attention heads and MLP neurons,
and `choose_pruning.py` reads from those how far the model can be pruned. `compress` then
trains the arms on the model pruned that far, beside the whole model's baseline and
proposal, at three seeds. The two baselines `limit` already trained are the ones `compress`
compares with at that seed, in a trial as in the job, so it never trains them again
(`Sweep.extends`). Every pruned run takes its masks from what `rank_components.py` filed.

The runs land under their own timestamp, and are still comparable to the reported nine:
a seed fixes the initialisation and the batch order, so a run here at seed 42 sees
exactly what the reported runs at seed 42 saw. Nothing needs the timestamp afterwards —
the analyses find a variant's finished run by its name — and a run that already finished
is not trained again, so a sweep that was interrupted resumes where it stopped.

Each run trains in a process of its own, which this one starts and waits for. A run does
not hand all its host memory back when it returns — the second run of a process starts
with what the first left — and the peak at the start of the final evaluation is already
close to what the training machine held (30GB and 7GB of swap). On 2026-11-26 the second
position run was killed there by the kernel, and took the whole job with it. A process
that ends gives everything back, whatever was holding it. The subspace is pulled back in
a process of its own for the same reason: it opens a baseline's 6GB checkpoint.

`--debug` proves the wiring in minutes before GPU days are committed to it. It trains the
first two seeds — every kind of run the sweep has, and the fewest a paired difference can
be taken over — on splits cut down to a smoke test, as `*_debug` runs, and sets
$TASKALIGN_DEBUG so that what reads them reads nothing else (`cfg.debug`). Send the
`*_debug` runs in runs/ and snapshots/ to the trash afterwards.
"""

from __future__ import annotations

import os

# Must be set before the CUDA allocator is first used (i.e. before .to("cuda")).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import torch

from taskalign.analysis import (
    BATCH,
    DIRECTION,
    DIRECTION_ARMS,
    KEPT_SHARES,
    LAYER_VARIANTS,
    PRIMARY_DIM,
    PROMPTS,
    RELOCATED,
    RELOCATED_ARMS,
    RETAKE,
    RETAKE_SEEDS,
    SEEDS,
    STRENGTH_VARIANTS,
    SWEEP_SEEDS,
    TRACKED,
    TRACKED_ARMS,
    TRIAL_PROMPTS,
    UNPRUNED,
    Arm,
    active_seeds,
    analysis_path,
    answer_subspace,
    answer_tracker,
    chosen_share,
    finished_timestamp,
    kept_variant,
    pruning_at,
    pruning_groups,
    run_id,
)
from taskalign.config import cfg
from taskalign.training import Settings, Subspace, run_training
from taskalign.utils import load_json, timestamp

MAP_PATH = analysis_path("probe_dependence_map.py")

# What one sweep trains at each seed: a variant name, its settings, and the arms run there.
Variants = tuple[tuple[str, Settings, tuple[Arm, ...]], ...]


def strengths() -> Variants:
    """The alignment weights either side of the reported 0.1."""
    weights = (0.03, 0.3, 1.0)
    return tuple(
        (name, Settings(align_weight=w), ("proposal",))
        for name, w in zip(STRENGTH_VARIANTS, weights, strict=True)
    )


def layers() -> Variants:
    """The other question the study leaves open: "why layer 16?" """
    return tuple(
        (name, Settings(layers=(layer,)), ("proposal",))
        for name, layer in zip(LAYER_VARIANTS, (8, 24), strict=True)
    )


def chosen_position() -> Variants:
    """The site the baseline's map chose, at the layer and weight the study reports."""
    if not MAP_PATH.exists():
        raise SystemExit(
            f"{MAP_PATH.name} is not there, so no position has been chosen. "
            f"Run `python scripts/probe_dependence_map.py reported` first."
        )
    choice = load_json(MAP_PATH)["choice"]
    site = Settings(layers=(choice["layer"],), positions=tuple(choice["positions"]))
    return ((RELOCATED, site, RELOCATED_ARMS),)


def direction() -> Variants:
    """The reported baseline and proposal, then both aligned arms in the answer subspace.

    The width is the one §8.5 reads every verdict at, so the 32 directions the relative
    sensitivity averages over are the ones pulled back to build the subspace.
    """
    return (
        (RETAKE, Settings(), ("baseline", "proposal")),
        (DIRECTION, Settings(align_subspace=PRIMARY_DIM), DIRECTION_ARMS),
    )


def retake() -> Variants:
    """The reported ablation, the one arm `direction` does not train."""
    return ((RETAKE, Settings(), ("ablation",)),)


def track() -> Variants:
    """The baseline recording its answer subspace, then the proposal and the ablation
    aligning inside theirs, all three measuring it every 500 steps.
    """
    return ((TRACKED, Settings(track_subspace=PRIMARY_DIM), TRACKED_ARMS),)


def limit() -> Variants:
    """The baseline on the whole model, then on each share of it, largest first."""
    return (
        (UNPRUNED, Settings(), ("baseline",)),
        *((kept_variant(share), Settings(keep=share), ("baseline",)) for share in KEPT_SHARES),
    )


def compress() -> Variants:
    """The whole model's baseline and proposal, and the arms at the share `limit` settled."""
    share = chosen_share()
    return tuple(
        (variant, Settings(keep=None if variant == UNPRUNED else share), arms)
        for variant, arms in pruning_groups(share)
    )


class Sweep(NamedTuple):
    """What one sweep changes, and the seeds it runs each change at.

    `extends` marks a sweep that counts another's runs among its own. A trial trains every
    run afresh, whatever an earlier trial left; one that extends another keeps what that one
    finished, or the analyses would find two runs under one name.
    """

    variants: Callable[[], Variants]
    seeds: tuple[int, ...]
    extends: bool = False


# The variant names are the analyses' (`taskalign.analysis.experiment`): a name becomes
# part of the run directory, and it is what the analyses find the run by.
SWEEPS: dict[str, Sweep] = {
    "strength":  Sweep(strengths, SWEEP_SEEDS),
    "layer":     Sweep(layers, SWEEP_SEEDS),
    "position":  Sweep(chosen_position, SEEDS),
    "direction": Sweep(direction, RETAKE_SEEDS),
    "retake":    Sweep(retake, RETAKE_SEEDS),
    "track":     Sweep(track, RETAKE_SEEDS),
    "limit":     Sweep(limit, SWEEP_SEEDS),
    "compress":  Sweep(compress, SEEDS, extends=True),
}


def subspace_path(seed: int) -> Path:
    """Where the subspace pulled back from a seed's baseline is kept: beside its weights."""
    return cfg.runs_root / run_id("baseline", seed, RETAKE) / "subspace.pt"


def pull_back_subspace(seed: int, width: int, prompts: int) -> None:
    """Pull back the seed's baseline's answer directions, and keep them for its runs."""
    source = run_id("baseline", seed, RETAKE)
    basis = answer_subspace("baseline", seed, RETAKE, width, prompts, BATCH)
    torch.save(
        {"basis": basis, "source": f"J(U_{width}) of {source}, "
                                   f"over the first {prompts} questions of val_balanced"},
        subspace_path(seed),
    )
    print(f"subspace of width {width} pulled back from {source} over {prompts} prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("sweep", choices=SWEEPS)
    parser.add_argument("--debug", action="store_true",
                        help="a smoke test of the first two seeds that finishes in minutes")
    # How this script starts itself for one step; not for the command line.
    parser.add_argument("--only", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--subspace", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--timestamp", help=argparse.SUPPRESS)
    args = parser.parse_args()

    debug = args.debug or cfg.debug
    if debug:
        os.environ["TASKALIGN_DEBUG"] = "1"
    sweep = SWEEPS[args.sweep]
    runs = [
        (seed, variant, settings, arm)
        for seed in active_seeds(sweep.seeds)
        for variant, settings, arms in sweep.variants()
        for arm in arms
    ]

    prompts = TRIAL_PROMPTS if debug else PROMPTS

    if args.subspace is not None:
        seed, _, settings, _ = runs[args.subspace]
        pull_back_subspace(seed, settings.align_subspace, prompts)
        raise SystemExit

    if args.only is not None:
        seed, variant, settings, arm = runs[args.only]
        subspace = tracker = pruning = None
        if settings.align_subspace is not None:
            subspace = Subspace(**torch.load(subspace_path(seed), weights_only=False))
        if settings.track_subspace is not None:
            tracker = answer_tracker(settings.track_subspace, prompts, BATCH)
        if settings.keep is not None:
            pruning = pruning_at(settings.keep)
        run_training(
            arm, seed, settings.as_debug() if debug else settings,
            timestamp=args.timestamp, variant=variant,
            subspace=subspace, tracker=tracker, pruning=pruning,
        )
        raise SystemExit

    ts = timestamp()
    print(f"sweep timestamp: {ts}\n")

    def step(flag: str, i: int, what: str) -> None:
        command = [sys.executable, __file__, args.sweep, flag, str(i), "--timestamp", ts]
        if status := subprocess.run(command + ["--debug"] * debug, check=False).returncode:
            raise SystemExit(f"{what} stopped with status {status}; "
                             f"the runs after it were not started")

    # Seed-major, so an interrupted sweep leaves whole comparisons behind.
    for i, (seed, variant, settings, arm) in enumerate(runs):
        header = (f"Run {i + 1}/{len(runs)}: {variant} {arm} (seed {seed})  ·  weight "
                  f"{settings.align_weight}, layers {settings.layers}, "
                  f"positions {settings.positions}"
                  + (f", subspace {settings.align_subspace}" if settings.align_subspace else "")
                  + (f", tracked subspace {settings.track_subspace} every "
                     f"{(settings.as_debug() if debug else settings).track_every} steps"
                     if settings.track_subspace else "")
                  + (f", keeping {settings.keep:.1%}" if settings.keep else ""))
        if (sweep.extends or not debug) and (done := finished_timestamp(variant, arm, seed)):
            print(f"\n⏭️  {header}\n    already finished under {done} — not trained again")
            continue
        print(f"\n{'=' * 79}\n▶️  {header}\n{'=' * 79}", flush=True)
        if settings.align_subspace is not None and not subspace_path(seed).exists():
            step("--subspace", i, f"pulling back the subspace for seed {seed}")
        step("--only", i, f"run {i + 1}/{len(runs)}")

    print(f"\n{'=' * 79}\n✅ All {len(runs)} runs of the {args.sweep} sweep are in.\n{'=' * 79}\n")
