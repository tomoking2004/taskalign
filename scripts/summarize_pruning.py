"""Read the runs of §8.6, and name the row of its table. No GPU.

context.md §8.6 prunes the model as far as its accuracy holds, aligns it as §5 aligned the
whole one, and wrote down beforehand what each outcome would mean. The readings are taken
at the width fixed beforehand, pairing runs by seed:

- **The change** is the proposal's relative sensitivity less its baseline's, as a share of
  the baseline's (§A.4's quantity). Pruned and whole models may lean on the site to
  different degrees, so the two are compared in this relative change, not in the raw one.
- **The interaction** is the pruned model's change less the whole model's: above zero, the
  fall the study found is smaller once the spare parts are gone.
- **The row** follows from the two and from the pruned model's accuracy (`pruned_outcome`).

Beside the row stand what it is qualified by: whether the pruned fall is the labels' doing
(proposal less ablation), whether the pruned model pays in accuracy, whether the pruned
baseline leans on the site more than the whole one — the check that pruning took redundancy
away — and the signature's probe accuracy, the check that alignment still works on the
pruned model. The other widths are filed too and decide nothing. The relative
sensitivities come from `probe_pruning.py`, and a file it wrote for other runs than the
ones finished now is refused.
"""

from __future__ import annotations

from collections.abc import Callable

from taskalign.analysis import (
    DIMS,
    PRIMARY_DIM,
    PRUNED_OUTCOMES,
    UNPRUNED,
    PairedDifference,
    analysis_path,
    chosen_share,
    interval,
    kept_variant,
    paired_difference,
    pruned_outcome,
    reported_accuracy,
    representations,
    run_id,
    side,
    signature_accuracy,
    summarize,
)
from taskalign.utils import load_json, save_json

MEASURED = analysis_path("probe_pruning.py")
OUT_PATH = analysis_path(__file__)

SHARE  = chosen_share()
PRUNED = kept_variant(SHARE)
# The differences filed for every quantity, `<left>_minus_<right>` by run name: the pruned
# model's two, the whole model's one, and what pruning alone did to the baseline.
DIFFERENCES = {
    "pruned_proposal_minus_baseline": (f"{PRUNED}_proposal", f"{PRUNED}_baseline"),
    "pruned_proposal_minus_ablation": (f"{PRUNED}_proposal", f"{PRUNED}_ablation"),
    "whole_proposal_minus_baseline":  (f"{UNPRUNED}_proposal", f"{UNPRUNED}_baseline"),
    "pruned_minus_whole_baseline":    (f"{PRUNED}_baseline", f"{UNPRUNED}_baseline"),
}

BySeed = dict[int, float]


def bracket(d: PairedDifference, digits: int = 4) -> str:
    """A difference as `mean [low, high]`, starred when its interval excludes zero."""
    star = " *" if d["excludes_zero"] else ""
    return f"{d['mean']:+.{digits}f} [{d['ci_low']:+.{digits}f}, {d['ci_high']:+.{digits}f}]{star}"


def relative_change(after: BySeed, before: BySeed) -> BySeed:
    """Each seed's change from `before`, as a share of it."""
    return {seed: after[seed] / before[seed] - 1 for seed in after}


if __name__ == "__main__":
    if not MEASURED.exists():
        raise SystemExit(f"{MEASURED} is not there. Run `python scripts/probe_pruning.py` first.")
    measured = load_json(MEASURED)
    runs = measured["runs"]
    if missing := {name for pair in DIFFERENCES.values() for name in pair} - set(runs):
        raise SystemExit(f"{MEASURED.name} has no {sorted(missing)}. "
                         f"Measure again (`probe_pruning.py`).")
    for key, filed in measured["run_ids"].items():
        name, seed = key.split("/")
        variant, arm = name.split("_", 1)
        if (now := run_id(arm, int(seed), variant)) != filed:
            raise SystemExit(f"{MEASURED.name} measured {filed}, and the run finished now is "
                             f"{now}. Measure again (`probe_pruning.py`).")
    seeds = sorted(int(seed) for seed in runs[f"{PRUNED}_baseline"])

    def by_run(read: Callable[[str, str, int], float]) -> dict[str, BySeed]:
        return {
            name: {seed: read(*name.split("_", 1), seed) for seed in seeds} for name in runs
        }

    def compared(values: dict[str, BySeed]) -> dict[str, dict]:
        return {
            **{name: summarize(by_seed) for name, by_seed in values.items()},
            **{
                name: paired_difference(values[left], values[right])
                for name, (left, right) in DIFFERENCES.items()
            },
        }

    # ── how hard the answer leans on the site ─────────────────────────────────
    sensitivity = {}
    for m in DIMS:
        at_width = by_run(
            lambda variant, arm, seed, m=m:
            runs[f"{variant}_{arm}"][str(seed)]["sensitivity"][str(m)]
        )
        changes = {
            model: relative_change(at_width[f"{variant}_proposal"], at_width[f"{variant}_baseline"])
            for model, variant in (("pruned", PRUNED), ("whole", UNPRUNED))
        }
        sensitivity[str(m)] = compared(at_width) | {
            **{f"{model}_change": interval(change) for model, change in changes.items()},
            "interaction": paired_difference(changes["pruned"], changes["whole"]),
        }

    # ── what the model answers, and what the representation carries ───────────
    accuracy = compared(by_run(lambda variant, arm, seed: reported_accuracy(arm, seed, variant)))
    probe = compared(by_run(
        lambda variant, arm, seed: signature_accuracy(*representations(arm, seed, variant)[:2])
    ))

    at_primary = sensitivity[str(PRIMARY_DIM)]
    found = pruned_outcome(
        side(at_primary["pruned_change"]),
        side(at_primary["interaction"]),
        {
            "proposal_minus_baseline": side(accuracy["pruned_proposal_minus_baseline"]),
            "proposal_minus_ablation": side(accuracy["pruned_proposal_minus_ablation"]),
        },
    )
    qualified = {
        "fall_by_labels": found == "falls"
        and side(at_primary["pruned_proposal_minus_ablation"]) == "below",
        "pruned_alignment_costs_accuracy":
            side(accuracy["pruned_proposal_minus_baseline"]) == "below",
        "pruned_baseline_leans_more":
            side(at_primary["pruned_minus_whole_baseline"]) == "above",
    }

    print(f"seeds {seeds} · whole model ({UNPRUNED}) and pruned to {SHARE:.1%} ({PRUNED})\n")
    for m in DIMS:
        read = sensitivity[str(m)]
        mark = "  ← the width the row is read at" if m == PRIMARY_DIM else ""
        print(f"relative sensitivity, m = {m}{mark}")
        for name in runs:
            print(f"{name:>32}  {read[name]['mean']:.4f}")
        for name in (*DIFFERENCES, "pruned_change", "whole_change", "interaction"):
            print(f"{name:>32}  {bracket(read[name])}")
    for title, read, digits in (("accuracy (%)", accuracy, 2), ("probe accuracy", probe, 4)):
        print(f"\n{title}")
        for name in runs:
            print(f"{name:>32}  {read[name]['mean']:.{digits}f}")
        for name in DIFFERENCES:
            print(f"{name:>32}  {bracket(read[name], digits)}")
    print(f"\n* interval excludes 0.\nrow {PRUNED_OUTCOMES.index(found) + 1} of §8.6's table: "
          f"{found}")
    for name, holds in qualified.items():
        print(f"{name}: {holds}")

    save_json({
        "run_ids": measured["run_ids"],
        "share": SHARE,
        "primary_dim": PRIMARY_DIM,
        "sensitivity": sensitivity,
        "accuracy": accuracy,
        "probe_accuracy": probe,
        "row": PRUNED_OUTCOMES.index(found) + 1,
        "outcome": found,
        **qualified,
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
