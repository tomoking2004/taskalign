"""Measure the runs of §8.5's fourth step: how hard the answer leans on the site, and whether
the tracking kept up.

context.md §8.5's fourth step measures the answer subspace `J(U_32)` again every 500 steps
while a run trains, and aligns inside the latest; its table asks whether the answer still
comes to lean on the site less. The table is read from the relative sensitivity of §A.4's
third stage, measured as `probe_direction.py` measures the third step's: at the site the
runs aligned (layer 16, the last prompt token), along each run's own answer directions,
over the first 64 questions of the report set, at the three widths. Four runs at each seed
are measured in one pass — the baseline that recorded its subspace, the proposal and the
ablation that tracked their own, and the proposal fixed inside the subspace of a trained
baseline. The fixed one is the third step's run, which the job does not train again
(2026-12-14): the step's values are not for the paper.

**Where each subspace ended up is measured beside it.** `J(U_32)` is pulled back from each
run's trained weights the way the subspaces were pulled back while training
(`answer_subspace`), and compared by the mean cosine of the principal angles, which is 1
for one subspace and falls as they part:

- the fixed proposal's, against the subspace it was fixed in — the third step's quantity.
  Its yardstick is the same mean between the trained `J(U_32)` of two baselines, taken
  from this job's baselines, as everything the step reads against a baseline is;
- each tracked run's, against the last subspace it measured, to see whether the tracking
  kept up.

How far the tracked subspaces moved from one measurement to the next is in the runs' own
records, so nothing here needs it; `summarize_tracking.py` reads both and names the rows.

Under $TASKALIGN_DEBUG (a trial, `cfg.debug`) it reads the `*_debug` runs the trial
trained, at its seeds, over the shortest prefix of prompts, and files under
`analyses/debug/`. There is no `*_debug` fixed proposal, so a trial reads the third step's
own at those seeds (`outside_trial`): whether those very runs — their weights and the
subspace each kept — can be read is the one thing the job does not train, and so the one
thing only a trial can prove before the job is committed to days. They are only read.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from itertools import combinations
from statistics import fmean
from typing import Any

import torch
from train4all.utils import empty_cuda_cache

from taskalign.analysis import (
    BATCH,
    DIMS,
    DIRECTION,
    MODEL,
    PRIMARY_DIM,
    PROMPTS,
    RETAKE_SEEDS,
    TRACKED,
    TRACKED_ARMS,
    TRIAL_PROMPTS,
    Arm,
    active_seeds,
    align_subspace,
    analysis_path,
    answer_subspace,
    answer_token_rows,
    constrained_layer,
    jacobian_batches,
    load_for_jacobian,
    output_basis,
    outside_trial,
    require_checkpoints,
    run_id,
    sensitivities,
    tracked_subspaces,
)
from taskalign.config import cfg
from taskalign.models import SmolVLMProcessor
from taskalign.pairwise import mean_principal_cosine
from taskalign.utils import load_json, save_json

# The runs each seed contributes, by the name the results file them under, in the order
# §8.5 lists the step's arms: the job's own, then the third step's fixed proposal.
# `summarize_tracking.py` reads them by these names.
GROUPS: tuple[tuple[str, tuple[Arm, ...]], ...] = (
    (TRACKED, TRACKED_ARMS),
    (DIRECTION, ("proposal",)),
)
RUNS: dict[str, tuple[str, Arm]] = {
    f"{variant}_{arm}": (variant, arm) for variant, arms in GROUPS for arm in arms
}

SEEDS    = active_seeds(RETAKE_SEEDS)
PROMPTED = TRIAL_PROMPTS if cfg.debug else PROMPTS
OUT_PATH = analysis_path(__file__)


def reading(variant: str) -> AbstractContextManager[None]:
    """Where a variant's runs are read: the third step's from its job, even in a trial."""
    return outside_trial() if variant == DIRECTION else nullcontext()


if __name__ == "__main__":
    for variant, arms in GROUPS:
        with reading(variant):
            require_checkpoints(SEEDS, variant, arms=arms)
    layers = set()
    for variant, arm in RUNS.values():
        with reading(variant):
            layers |= {constrained_layer(arm, seed, variant)[0] for seed in SEEDS}
    if len(layers) != 1:
        raise SystemExit(f"The runs constrained different layers ({sorted(layers)}).")
    layer = layers.pop()

    testdev = load_json(cfg.gqa.testdev_questions)
    answer_rows = answer_token_rows({entry["answer"] for entry in testdev.values()}, MODEL)
    batches = jacobian_batches(SmolVLMProcessor(), PROMPTED, BATCH)
    counted = sum(len(b["prompt_lens"]) for b in batches)

    print(f"site: layer {layer} · {len(answer_rows):,} output-layer rows from the answer "
          f"vocabulary · {counted} prompts · seeds {list(SEEDS)}\n")

    results: dict[str, dict[str, Any]] = {name: {} for name in RUNS}
    for seed in SEEDS:
        for name, (variant, arm) in RUNS.items():
            with reading(variant):
                vlm, weight, source = load_for_jacobian(arm, seed, layer, cfg.device, variant)
            span = output_basis(weight, answer_rows, max(DIMS))
            per_prompt, _ = sensitivities(vlm, batches, span, ())
            del vlm, weight
            empty_cuda_cache()
            results[name][str(seed)] = {
                "output_layer": source,
                "sensitivity": {str(m): per_prompt[:, :m].mean().item() for m in DIMS},
            }
            print(f"[{variant} {arm} seed{seed}]  "
                  + "  ".join(f"m={m} {per_prompt[:, :m].mean().item():.4f}" for m in DIMS))

    # ── where each subspace ended up ─────────────────────────────────────────
    with reading(DIRECTION):
        fixed = {seed: align_subspace("proposal", seed, DIRECTION) for seed in SEEDS}
        widths = {basis.size(1) for basis in fixed.values()}
        if widths != {PRIMARY_DIM}:
            raise SystemExit(f"The fixed runs aligned inside widths {widths}, "
                             f"not {PRIMARY_DIM}.")
        fixed_after = {
            str(seed): mean_principal_cosine(
                fixed[seed],
                answer_subspace("proposal", seed, DIRECTION, PRIMARY_DIM, PROMPTED, BATCH),
            )
            for seed in SEEDS
        }

    tracked_after: dict[str, dict[str, float]] = {}
    trained_baseline: dict[int, torch.Tensor] = {}
    for arm in TRACKED_ARMS:
        tracked_after[arm] = {}
        for seed in SEEDS:
            last = tracked_subspaces(arm, seed, TRACKED)["bases"][-1]
            trained = answer_subspace(arm, seed, TRACKED, PRIMARY_DIM, PROMPTED, BATCH)
            tracked_after[arm][str(seed)] = mean_principal_cosine(last, trained)
            if arm == "baseline":
                trained_baseline[seed] = trained
    between = {
        f"{a}-{b}": mean_principal_cosine(trained_baseline[a], trained_baseline[b])
        for a, b in combinations(SEEDS, 2)
    }

    print(f"\nmean principal cosine, J(U_{PRIMARY_DIM}) after training vs. the fixed one: "
          + "  ".join(f"seed{s} {v:.3f}" for s, v in fixed_after.items()))
    print(f"the same between the trained baselines of two seeds (yardstick): "
          f"mean {fmean(between.values()):.3f} over {len(between)} pairs")
    for arm, by_seed in tracked_after.items():
        print(f"J(U_{PRIMARY_DIM}) after training vs. the last one tracked, {arm}: "
              + "  ".join(f"seed{s} {v:.3f}" for s, v in by_seed.items()))

    run_ids = {}
    for name, (variant, arm) in RUNS.items():
        with reading(variant):
            run_ids |= {f"{name}/{seed}": run_id(arm, seed, variant) for seed in SEEDS}
    save_json({
        "run_ids": run_ids,
        "site_layer": layer,
        "dims": list(DIMS),
        "primary_dim": PRIMARY_DIM,
        "answer_rows": len(answer_rows),
        "jacobian_prompts": counted,
        "subspace_prompts": PROMPTED,
        "runs": results,
        "subspace": {
            "fixed_after_training": fixed_after,
            "between_baselines": between,
            "tracked_after_training": tracked_after,
        },
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
