"""Choose how far to prune the model, from one baseline trained at each share. No GPU.

context.md §8.6 trains the baseline at seed 42 with the whole model and with 75, 50, 25 and
12.5% of every block's heads and neurons (`sweep.py limit`), and takes as the limit the
smallest share whose accuracy stays within the baseline's own movement between seeds
(`choose_share`). `sweep.py compress` then trains the arms at the share this writes.

Where the shares tried do not bracket the limit — the largest already loses too much, or
the smallest still does not — no share is chosen, and the script exits with status 3 after
filing what it read. §8.6 then asks for shares between the largest and the whole model, or
for ones below the smallest, to be added to `KEPT_SHARES`; the finished runs are not
trained again. A trial goes on regardless, with the largest share: its accuracies are of
runs trained for a few steps.
"""

from __future__ import annotations

from taskalign.analysis import (
    KEPT_SHARES,
    SWEEP_SEEDS,
    UNPRUNED,
    analysis_path,
    choose_share,
    kept_variant,
    reported_accuracy,
    run_id,
)
from taskalign.config import cfg
from taskalign.utils import save_json

SEED     = SWEEP_SEEDS[0]
OUT_PATH = analysis_path(__file__)

if __name__ == "__main__":
    variants = (UNPRUNED, *map(kept_variant, KEPT_SHARES))
    choice = choose_share({v: reported_accuracy("baseline", SEED, v) for v in variants})
    if cfg.debug:
        choice |= {"share": max(KEPT_SHARES), "reading": "trial"}

    print(f"baseline, seed {SEED} · a drop of up to {choice['margin']}pt is within seeds\n")
    for variant in variants:
        drop = choice["drop"].get(variant)
        print(f"{variant:>10}  {choice['accuracy'][variant]:.2f}%"
              + ("" if drop is None else f"  {-drop:+.2f}pt"))
    print(f"\n{choice['reading']}: "
          + ("no share" if choice["share"] is None else kept_variant(choice["share"])))

    save_json(
        {"seed": SEED, "run_ids": {v: run_id("baseline", SEED, v) for v in variants}, **choice},
        OUT_PATH,
    )
    print(f"written: {OUT_PATH}")
    if choice["share"] is None:
        raise SystemExit(3)
