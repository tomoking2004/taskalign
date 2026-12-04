"""Read the runs of §8.5's third step, and name the outcome. No GPU.

context.md §8.5's third step aligns inside the answer subspace its seed's baseline pulled
back, and asks of the runs trained so whether the answer leans on the site less than the
baseline's does, and whether that is the labels' doing. What each outcome means was
written down before the runs existed, as the same table the second step reads; this
computes the four paired differences it is read from — the relative sensitivity at the
width fixed beforehand, and the accuracy, each of the aligned proposal against the
baseline and against the aligned ablation — and names the row (`outcome`). The other
widths are reported beside it.

Two differences are laid beside the table and decide nothing. The aligned proposal
against the proposal aligned on the whole vector says what confining the direction
changed. The latter against the baseline is the condition §8.5 puts on reading the rows
in which the sensitivity does not fall: they are compatible with "§5.3's fall came from
the structure sitting off the answer directions" only if, in the same job, the
unconfined proposal's sensitivity falls. Beside them, whether the fixed subspace was
still where the answer moves after training, against the yardstick of two baselines'.

Every run is the job's own: the baseline and the unconfined proposal are the retake's,
trained beside the aligned arms (context.md §8, the opening). The relative sensitivities
come from `probe_direction.py`, and a file it wrote for other runs than the ones finished
now is refused. Under $TASKALIGN_DEBUG (a trial) it reads the trial's.
"""

from __future__ import annotations

from collections.abc import Callable
from statistics import fmean
from typing import Any

from taskalign.analysis import (
    DIMS,
    DIRECTION,
    OUTCOMES,
    PRIMARY_DIM,
    RETAKE,
    PairedDifference,
    analysis_path,
    outcome,
    paired_difference,
    reported_accuracy,
    run_id,
    summarize,
)
from taskalign.utils import load_json, save_json

MEASURED = analysis_path("probe_direction.py")
OUT_PATH = analysis_path(__file__)

# The runs by the names `probe_direction.py` files them under, and the names the table
# reads them by: its baseline is the retake's, its proposal and ablation the aligned two.
BASELINE   = f"{RETAKE}_baseline"
UNCONFINED = f"{RETAKE}_proposal"
PROPOSAL   = f"{DIRECTION}_proposal"
ABLATION   = f"{DIRECTION}_ablation"
TABLE = {"baseline": BASELINE, "proposal": PROPOSAL, "ablation": ABLATION}
# The differences filed, `<left>_minus_<right>` as the table names them, and in what
# they are read: the table's two, then the two described beside it.
DIFFERENCES = {
    "proposal_minus_baseline": (PROPOSAL, BASELINE),
    "proposal_minus_ablation": (PROPOSAL, ABLATION),
    "proposal_minus_unconfined": (PROPOSAL, UNCONFINED),
    "unconfined_minus_baseline": (UNCONFINED, BASELINE),
}
TABLE_DIFFERENCES = ("proposal_minus_baseline", "proposal_minus_ablation")
# The accuracy's: the table's two and what confining the direction changed. The condition
# on the unconfined proposal is on its sensitivity alone (see the module docstring).
ACCURACY_DIFFERENCES = (*TABLE_DIFFERENCES, "proposal_minus_unconfined")


def variant_and_arm(name: str) -> tuple[str, str]:
    """The run a name in `probe_direction.py`'s file stands for: `<variant>_<arm>`."""
    variant, arm = name.split("_", 1)
    return variant, arm


def compared(by_run: dict[str, dict[int, float]], names: tuple[str, ...]) -> dict[str, Any]:
    """Each run across the seeds, and the differences named."""
    return {
        **{name: summarize(values) for name, values in by_run.items()},
        **{
            name: paired_difference(by_run[DIFFERENCES[name][0]], by_run[DIFFERENCES[name][1]])
            for name in names
        },
    }


def bracket(d: PairedDifference, digits: int = 4) -> str:
    """A difference as `mean [low, high]`, starred when its interval excludes zero."""
    star = " *" if d["excludes_zero"] else ""
    return f"{d['mean']:+.{digits}f} [{d['ci_low']:+.{digits}f}, {d['ci_high']:+.{digits}f}]{star}"


if __name__ == "__main__":
    if not MEASURED.exists():
        raise SystemExit(f"{MEASURED} is not there. Run `python scripts/probe_direction.py` first.")
    measured = load_json(MEASURED)
    runs = measured["runs"]
    seeds = sorted(int(seed) for seed in runs[BASELINE])
    for key, filed in measured["run_ids"].items():
        name, seed = key.split("/")
        variant, arm = variant_and_arm(name)
        if (now := run_id(arm, int(seed), variant)) != filed:
            raise SystemExit(f"{MEASURED.name} measured {filed}, and the run finished now is "
                             f"{now}. Measure again (`probe_direction.py`).")

    def by_run(read: Callable[[str, int], float]) -> dict[str, dict[int, float]]:
        return {name: {seed: read(name, seed) for seed in seeds} for name in runs}

    def sensitivity_at(m: int) -> dict[str, dict[int, float]]:
        return by_run(lambda name, seed: runs[name][str(seed)]["sensitivity"][str(m)])

    sensitivity = {str(m): compared(sensitivity_at(m), tuple(DIFFERENCES)) for m in DIMS}

    def accuracy_of(name: str, seed: int) -> float:
        variant, arm = variant_and_arm(name)
        return reported_accuracy(arm, seed, variant)

    accuracy = compared(by_run(accuracy_of), ACCURACY_DIFFERENCES)

    at_primary = sensitivity[str(PRIMARY_DIM)]
    found = outcome(
        {name: at_primary[name] for name in TABLE_DIFFERENCES},
        {name: accuracy[name] for name in TABLE_DIFFERENCES},
    )

    after = {int(seed): value for seed, value in measured["subspace"]["after_training"].items()}
    between = measured["subspace"]["between_baselines"]
    subspace = {
        "after_training": summarize(after),
        "between_baselines": {
            "mean": fmean(between.values()),
            "min": min(between.values()),
            "max": max(between.values()),
            "pairs": between,
        },
    }

    print(f"seeds {seeds} · baseline and unconfined proposal from the {RETAKE} runs, "
          f"proposal and ablation aligned inside J(U_{PRIMARY_DIM})\n")
    for m in DIMS:
        read = sensitivity[str(m)]
        mark = "  ← the width the row is read at" if m == PRIMARY_DIM else ""
        print(f"relative sensitivity, m = {m}{mark}")
        for name in runs:
            print(f"{name:>28}  {read[name]['mean']:.4f}")
        for name in DIFFERENCES:
            print(f"{name:>28}  {bracket(read[name])}")
    print("\naccuracy (%)")
    for name in runs:
        print(f"{name:>28}  {accuracy[name]['mean']:.2f}")
    for name in ACCURACY_DIFFERENCES:
        print(f"{name:>28}  {bracket(accuracy[name], 2)}pt")
    print(f"\nmean principal cosine with the fixed J(U_{PRIMARY_DIM})")
    print(f"{'after training':>28}  "
          + "  ".join(f"seed{s} {v:.3f}" for s, v in sorted(after.items())))
    print(f"{'between two baselines':>28}  {subspace['between_baselines']['mean']:.3f} "
          f"(min {subspace['between_baselines']['min']:.3f}, "
          f"max {subspace['between_baselines']['max']:.3f}, {len(between)} pairs)")
    print(f"\n* interval excludes 0.\nrow {OUTCOMES.index(found) + 1} of §8.5's table: {found}")

    save_json({
        "run_ids": measured["run_ids"],
        "table": TABLE,
        "primary_dim": PRIMARY_DIM,
        "sensitivity": sensitivity,
        "accuracy": accuracy,
        "subspace": subspace,
        "row": OUTCOMES.index(found) + 1,
        "outcome": found,
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
