"""Read the runs of §8.5's fourth step, and name the outcomes. No GPU.

context.md §8.5's fourth step measures the answer subspace again every 500 steps while a
run trains, and aligns inside the latest. What each outcome means was written down before
the runs existed, in three readings:

- **The table**, the second and third steps' own (`outcome`): the relative sensitivity at
  the width fixed beforehand and the accuracy, each of the tracked proposal against the
  baseline and against the tracked ablation.
- **Tracking itself**: the tracked proposal against the third step's proposal, fixed
  inside the subspace of its seed's trained baseline, paired by seed. Above zero, tracking
  left the fall smaller; below, it made the fall larger; across zero, it changed nothing
  that can be told.
- **Convergence**: how far each tracked subspace moved from one measurement to the next —
  one minus the mean principal cosine of the two, 58 movements in an epoch — averaged over
  the last 15 (late) and the first 15 (early). The row is read from the late movement of
  the tracked proposal against the baseline's; the early one, and the ablation's, are laid
  beside it.

The rest is laid beside them and decides nothing: the other widths; where the fixed
subspace stood after training against the yardstick of two baselines' — the third step's
quantity — and whether each tracked run's last subspace was still where its trained
weights put the answer directions.

Every run is the job's own but the fixed proposal, which is the third step's: the step's
values are not for the paper, so that arm was not trained again (2026-12-14). Every
reading against a baseline is therefore against the job's own. The relative sensitivities
and the subspaces after training come from `probe_tracking.py`, and a file it wrote for
other runs than the ones finished now is refused; the movements come from the runs'
records. Under $TASKALIGN_DEBUG (a trial) it reads the trial's, with the third step's
fixed proposals at its seeds (`probe_tracking.py` says why), and averages the movements
over one measurement apiece, as a trial measures a handful.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from statistics import fmean
from typing import Any

from taskalign.analysis import (
    DIMS,
    DIRECTION,
    OUTCOMES,
    PRIMARY_DIM,
    TRACKED,
    PairedDifference,
    analysis_path,
    outcome,
    outside_trial,
    paired_difference,
    reported_accuracy,
    run_id,
    summarize,
    tracked_subspaces,
)
from taskalign.config import cfg
from taskalign.utils import load_json, save_json

MEASURED = analysis_path("probe_tracking.py")
OUT_PATH = analysis_path(__file__)

# The runs by the names `probe_tracking.py` files them under, and the names the readings
# use for them: the table's baseline, proposal and ablation are the three tracked runs,
# and the fixed proposal is the third step's.
BASELINE = f"{TRACKED}_baseline"
PROPOSAL = f"{TRACKED}_proposal"
ABLATION = f"{TRACKED}_ablation"
FIXED_PROPOSAL = f"{DIRECTION}_proposal"
TABLE = {"baseline": BASELINE, "proposal": PROPOSAL, "ablation": ABLATION}
# The differences filed, `<left>_minus_<right>`, in the order they are read: the table's
# two, then what tracking changed.
DIFFERENCES = {
    "proposal_minus_baseline": (PROPOSAL, BASELINE),
    "proposal_minus_ablation": (PROPOSAL, ABLATION),
    "tracked_minus_fixed": (PROPOSAL, FIXED_PROPOSAL),
}
TABLE_DIFFERENCES = ("proposal_minus_baseline", "proposal_minus_ablation")

# How many movements the late and the early ones each average, fixed before the runs
# (§8.5): 15 of the 58. A trial measures a handful, and averages one apiece.
WINDOW = 1 if cfg.debug else 15
# The tracked arms whose movements are read against the baseline's.
MOVING = {"proposal": PROPOSAL, "ablation": ABLATION}

# The readings of an interval §8.5 gives tracking itself and the late movement, by the
# side of zero it falls on.
TRACKING_READINGS = {
    "above": "fall_smaller",
    "across": "fall_unchanged",
    "below": "fall_larger",
}
MOVEMENT_READINGS = {
    "above": "keeps_moving",
    "across": "undecided",
    "below": "settles",
}


def variant_and_arm(name: str) -> tuple[str, str]:
    """The run a name in `probe_tracking.py`'s file stands for: `<variant>_<arm>`."""
    variant, arm = name.split("_", 1)
    return variant, arm


def reading(variant: str) -> AbstractContextManager[None]:
    """Where a variant's runs are read: the third step's from its job, even in a trial."""
    return outside_trial() if variant == DIRECTION else nullcontext()


def side(d: PairedDifference) -> str:
    """Which side of zero an interval falls on: `above`, `below`, or `across`."""
    if not d["excludes_zero"]:
        return "across"
    return "above" if d["mean"] > 0 else "below"


def compared(by_run: dict[str, dict[int, float]], names: tuple[str, ...]) -> dict[str, Any]:
    """Each run across the seeds, and the differences named."""
    return {
        **{name: summarize(values) for name, values in by_run.items()},
        **{
            name: paired_difference(by_run[DIFFERENCES[name][0]], by_run[DIFFERENCES[name][1]])
            for name in names
        },
    }


def movements(name: str, seeds: list[int]) -> dict[int, list[float]]:
    """How far a tracked run's subspace moved at each measurement after the first, by seed.

    Refused unless every seed measured at the same steps, and enough of them for the late
    and the early movements not to share one.
    """
    variant, arm = variant_and_arm(name)
    records = {seed: tracked_subspaces(arm, seed, variant) for seed in seeds}
    steps = {tuple(record["steps"]) for record in records.values()}
    if len(steps) != 1:
        raise SystemExit(f"The {name} runs measured their subspaces at different steps.")
    moved = {seed: [1 - cosine for cosine in record["cosines"]] for seed, record in records.items()}
    if (count := len(next(iter(moved.values())))) < 2 * WINDOW:
        raise SystemExit(f"The {name} runs moved {count} times; the late and the early "
                         f"movements need {2 * WINDOW}.")
    return moved


def bracket(d: PairedDifference, digits: int = 4) -> str:
    """A difference as `mean [low, high]`, starred when its interval excludes zero."""
    star = " *" if d["excludes_zero"] else ""
    return f"{d['mean']:+.{digits}f} [{d['ci_low']:+.{digits}f}, {d['ci_high']:+.{digits}f}]{star}"


if __name__ == "__main__":
    if not MEASURED.exists():
        raise SystemExit(f"{MEASURED} is not there. Run `python scripts/probe_tracking.py` first.")
    measured = load_json(MEASURED)
    runs = measured["runs"]
    seeds = sorted(int(seed) for seed in runs[BASELINE])
    for key, filed in measured["run_ids"].items():
        name, seed = key.split("/")
        variant, arm = variant_and_arm(name)
        with reading(variant):
            now = run_id(arm, int(seed), variant)
        if now != filed:
            raise SystemExit(f"{MEASURED.name} measured {filed}, and the run finished now is "
                             f"{now}. Measure again (`probe_tracking.py`).")

    def by_run(read: Callable[[str, int], float]) -> dict[str, dict[int, float]]:
        return {name: {seed: read(name, seed) for seed in seeds} for name in runs}

    def sensitivity_at(m: int) -> dict[str, dict[int, float]]:
        return by_run(lambda name, seed: runs[name][str(seed)]["sensitivity"][str(m)])

    sensitivity = {str(m): compared(sensitivity_at(m), tuple(DIFFERENCES)) for m in DIMS}

    def accuracy_of(name: str, seed: int) -> float:
        variant, arm = variant_and_arm(name)
        with reading(variant):
            return reported_accuracy(arm, seed, variant)

    accuracy = compared(by_run(accuracy_of), tuple(DIFFERENCES))

    at_primary = sensitivity[str(PRIMARY_DIM)]
    found = outcome(
        {name: at_primary[name] for name in TABLE_DIFFERENCES},
        {name: accuracy[name] for name in TABLE_DIFFERENCES},
    )
    tracking = TRACKING_READINGS[side(at_primary["tracked_minus_fixed"])]

    # ── convergence ───────────────────────────────────────────────────────────
    moved = {name: movements(name, seeds) for name in (BASELINE, PROPOSAL, ABLATION)}
    stretches: dict[str, Callable[[list[float]], list[float]]] = {
        "late": lambda values: values[-WINDOW:],
        "early": lambda values: values[:WINDOW],
    }
    movement: dict[str, Any] = {}
    for stretch, take in stretches.items():
        by_arm = {
            name: {seed: fmean(take(values)) for seed, values in by_seed.items()}
            for name, by_seed in moved.items()
        }
        movement[stretch] = {
            **{name: summarize(values) for name, values in by_arm.items()},
            **{
                f"{arm}_minus_baseline": paired_difference(by_arm[name], by_arm[BASELINE])
                for arm, name in MOVING.items()
            },
        }
    late_reading = MOVEMENT_READINGS[side(movement["late"]["proposal_minus_baseline"])]

    # ── where the subspaces ended up ──────────────────────────────────────────
    filed_subspaces = measured["subspace"]
    between = filed_subspaces["between_baselines"]
    subspace = {
        "fixed_after_training": summarize(
            {int(seed): v for seed, v in filed_subspaces["fixed_after_training"].items()}
        ),
        "between_baselines": {
            "mean": fmean(between.values()),
            "min": min(between.values()),
            "max": max(between.values()),
            "pairs": between,
        },
        "tracked_after_training": {
            arm: summarize({int(seed): v for seed, v in by_seed.items()})
            for arm, by_seed in filed_subspaces["tracked_after_training"].items()
        },
    }

    print(f"seeds {seeds} · baseline, proposal and ablation tracking J(U_{PRIMARY_DIM}), "
          f"and a proposal fixed in the baseline's\n")
    for m in DIMS:
        read = sensitivity[str(m)]
        mark = "  ← the width the rows are read at" if m == PRIMARY_DIM else ""
        print(f"relative sensitivity, m = {m}{mark}")
        for name in runs:
            print(f"{name:>28}  {read[name]['mean']:.4f}")
        for name in DIFFERENCES:
            print(f"{name:>28}  {bracket(read[name])}")
    print("\naccuracy (%)")
    for name in runs:
        print(f"{name:>28}  {accuracy[name]['mean']:.2f}")
    for name in DIFFERENCES:
        print(f"{name:>28}  {bracket(accuracy[name], 2)}pt")
    for stretch in stretches:
        print(f"\n{stretch} movement (1 − mean principal cosine, {WINDOW} apiece)")
        for name in moved:
            print(f"{name:>28}  {movement[stretch][name]['mean']:.5f}")
        for arm in MOVING:
            print(f"{arm + '_minus_baseline':>28}  "
                  f"{bracket(movement[stretch][f'{arm}_minus_baseline'], 5)}")
    print(f"\nmean principal cosine of J(U_{PRIMARY_DIM}) after training")
    print(f"{'with the fixed one':>28}  "
          + "  ".join(f"seed{s} {v:.3f}"
                      for s, v in subspace["fixed_after_training"]["per_seed"].items()))
    print(f"{'between two baselines':>28}  {subspace['between_baselines']['mean']:.3f} "
          f"(min {subspace['between_baselines']['min']:.3f}, "
          f"max {subspace['between_baselines']['max']:.3f}, {len(between)} pairs)")
    for arm, read in subspace["tracked_after_training"].items():
        print(f"{'with the last tracked, ' + arm:>28}  {read['mean']:.3f}")
    print(f"\n* interval excludes 0.\nrow {OUTCOMES.index(found) + 1} of §8.5's table: {found}"
          f"\ntracking itself: {tracking}\nlate movement: {late_reading}")

    save_json({
        "run_ids": measured["run_ids"],
        "table": TABLE,
        "primary_dim": PRIMARY_DIM,
        "window": WINDOW,
        "sensitivity": sensitivity,
        "accuracy": accuracy,
        "movement": movement,
        "subspace": subspace,
        "row": OUTCOMES.index(found) + 1,
        "outcome": found,
        "tracking": tracking,
        "late_movement": late_reading,
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
