"""Measure the runs of §8.5's third step: how hard the answer leans on the site, and where.

context.md §8.5's third step confines the alignment to a fixed subspace — the answer
directions `J(U_32)` its seed's baseline pulled back — and asks whether the answer still
comes to lean on the site less. Its table is read from the relative sensitivity of §A.4's
third stage, measured exactly as §A.4 measured it: at the site the runs aligned (layer 16,
the last prompt token), along each run's own answer directions, over the first 64
questions of the report set, at the three widths. Four runs at each seed are measured —
the retake's baseline and proposal, and the proposal and the ablation aligned inside the
subspace — so the table's differences and the two descriptive ones come from one pass.

**Whether the subspace was still where the answer moves is measured beside it.** Training
moves the answer directions too. The aligned proposal's `J(U_32)` is pulled back again
from its trained weights, the way its fixed subspace was pulled back from the baseline's
(`answer_subspace`), and the two are compared by the mean cosine of their principal
angles, which is 1 for one subspace and falls as they part. The yardstick is the same
mean between the fixed subspaces of every two seeds — two baselines that differ only by
their seed. §8.5 reports both and decides nothing by them.

The accuracies are in the runs' own reports, so nothing here needs them;
`summarize_direction.py` reads both and names the row of the table. Under
$TASKALIGN_DEBUG (a trial, `cfg.debug`) it reads the `*_debug` runs at the seeds a trial
trains, over the shortest prefix of prompts, and files under `analyses/debug/`.
"""

from __future__ import annotations

from itertools import combinations
from statistics import fmean
from typing import Any

import torch
from train4all.utils import empty_cuda_cache

from taskalign.analysis import (
    BATCH,
    DIMS,
    DIRECTION,
    DIRECTION_ARMS,
    MODEL,
    PRIMARY_DIM,
    PROMPTS,
    RETAKE,
    RETAKE_SEEDS,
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
    require_checkpoints,
    run_id,
    sensitivities,
)
from taskalign.config import cfg
from taskalign.models import SmolVLMProcessor
from taskalign.utils import load_json, save_json

# The runs each seed contributes, by the name the results file them under: the retake's
# baseline and proposal (aligned on the whole vector), then the two aligned inside the
# subspace. `summarize_direction.py` reads them by these names.
RETAKE_ARMS: tuple[Arm, ...] = ("baseline", "proposal")
RUNS: dict[str, tuple[str, Arm]] = {
    f"{variant}_{arm}": (variant, arm)
    for variant, arms in ((RETAKE, RETAKE_ARMS), (DIRECTION, DIRECTION_ARMS))
    for arm in arms
}

SEEDS    = active_seeds(RETAKE_SEEDS)
PROMPTED = TRIAL_PROMPTS if cfg.debug else PROMPTS
OUT_PATH = analysis_path(__file__)


def principal_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """The mean cosine of the principal angles between two subspaces, each `(H, m)` orthonormal."""
    return torch.linalg.svdvals(a.double().T @ b.double()).clamp(max=1.0).mean().item()


if __name__ == "__main__":
    require_checkpoints(SEEDS, RETAKE, arms=RETAKE_ARMS)
    require_checkpoints(SEEDS, DIRECTION, arms=DIRECTION_ARMS)
    layers = {
        constrained_layer(arm, seed, variant)[0]
        for variant, arm in RUNS.values() for seed in SEEDS
    }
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

    # ── whether the fixed subspace stayed where the answer moves ──────────────
    fixed = {seed: align_subspace("proposal", seed, DIRECTION) for seed in SEEDS}
    widths = {basis.size(1) for basis in fixed.values()}
    if widths != {PRIMARY_DIM}:
        raise SystemExit(f"The direction runs aligned inside widths {widths}, not {PRIMARY_DIM}.")
    after = {}
    for seed in SEEDS:
        moved = answer_subspace("proposal", seed, DIRECTION, PRIMARY_DIM, PROMPTED, BATCH)
        after[str(seed)] = principal_cosine(fixed[seed], moved)
    between = {
        f"{a}-{b}": principal_cosine(fixed[a], fixed[b]) for a, b in combinations(SEEDS, 2)
    }
    print(f"\nmean principal cosine, J(U_{PRIMARY_DIM}) after training vs. the fixed one: "
          + "  ".join(f"seed{s} {v:.3f}" for s, v in after.items()))
    print(f"the same between the fixed subspaces of two seeds (yardstick): "
          f"mean {fmean(between.values()):.3f} over {len(between)} pairs")

    save_json({
        "run_ids": {
            f"{name}/{seed}": run_id(arm, seed, variant)
            for name, (variant, arm) in RUNS.items() for seed in SEEDS
        },
        "site_layer": layer,
        "dims": list(DIMS),
        "primary_dim": PRIMARY_DIM,
        "answer_rows": len(answer_rows),
        "jacobian_prompts": counted,
        "subspace_prompts": PROMPTED,
        "runs": results,
        "subspace": {
            "after_training": after,
            "between_baselines": between,
        },
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
