"""Measure §8.6's runs: how hard the answer leans on the site, with and without pruning.

context.md §8.6 aligns the pruned model at the site the reported experiment aligned, and
asks whether the answer still comes to lean on it less. The quantity is the relative
sensitivity of §A.4's third stage, measured as `probe_direction.py` and `probe_tracking.py`
measure it: at layer 16's last prompt token, along each run's own answer directions, over
the first 64 questions of the report set, at the three widths. Five runs at each seed are
measured in one pass — the whole model's baseline and proposal, and the pruned model's
three arms. `summarize_pruning.py` reads the table's row from them.

The pruned runs are compared as one model, so each must be missing the same components: a
run whose masks are not the ones the filed importance gives is refused.
"""

from __future__ import annotations

from typing import Any

import torch
from train4all.utils import empty_cuda_cache

from taskalign.analysis import (
    BATCH,
    DIMS,
    MODEL,
    PRIMARY_DIM,
    PROMPTS,
    SEEDS,
    TRIAL_PROMPTS,
    UNPRUNED,
    active_seeds,
    analysis_path,
    answer_token_rows,
    chosen_share,
    constrained_layer,
    jacobian_batches,
    load_for_jacobian,
    output_basis,
    pruning_at,
    pruning_groups,
    require_checkpoints,
    run_id,
    sensitivities,
)
from taskalign.config import cfg
from taskalign.models import SmolVLMProcessor
from taskalign.utils import load_json, save_json

SHARE    = chosen_share()
GROUPS   = pruning_groups(SHARE)
MEASURED = active_seeds(SEEDS)
PROMPTED = TRIAL_PROMPTS if cfg.debug else PROMPTS
OUT_PATH = analysis_path(__file__)


if __name__ == "__main__":
    for variant, arms in GROUPS:
        require_checkpoints(MEASURED, variant, arms=arms)
    runs = [(variant, arm) for variant, arms in GROUPS for arm in arms]
    layers = {constrained_layer(arm, seed, variant)[0] for variant, arm in runs
              for seed in MEASURED}
    if len(layers) != 1:
        raise SystemExit(f"The runs constrained different layers ({sorted(layers)}).")
    layer = layers.pop()

    testdev = load_json(cfg.gqa.testdev_questions)
    answer_rows = answer_token_rows({entry["answer"] for entry in testdev.values()}, MODEL)
    batches = jacobian_batches(SmolVLMProcessor(), PROMPTED, BATCH)
    counted = sum(len(b["prompt_lens"]) for b in batches)
    print(f"site: layer {layer} · {len(answer_rows):,} output-layer rows from the answer "
          f"vocabulary · {counted} prompts · seeds {list(MEASURED)}\n")

    masks = pruning_at(SHARE)
    results: dict[str, dict[str, Any]] = {f"{variant}_{arm}": {} for variant, arm in runs}
    for seed in MEASURED:
        for variant, arm in runs:
            vlm, weight, source = load_for_jacobian(arm, seed, layer, cfg.device, variant)
            if variant != UNPRUNED and not (
                torch.equal(vlm.head_mask.cpu().bool(), masks.heads)
                and torch.equal(vlm.neuron_mask.cpu().bool(), masks.neurons)
            ):
                raise SystemExit(f"{run_id(arm, seed, variant)} is missing other components "
                                 f"than the filed importance drops.")
            span = output_basis(weight, answer_rows, max(DIMS))
            per_prompt, _ = sensitivities(vlm, batches, span, ())
            del vlm, weight
            empty_cuda_cache()
            results[f"{variant}_{arm}"][str(seed)] = {
                "output_layer": source,
                "sensitivity": {str(m): per_prompt[:, :m].mean().item() for m in DIMS},
            }
            print(f"[{variant} {arm} seed{seed}]  "
                  + "  ".join(f"m={m} {per_prompt[:, :m].mean().item():.4f}" for m in DIMS))

    save_json({
        "run_ids": {f"{variant}_{arm}/{seed}": run_id(arm, seed, variant)
                    for variant, arm in runs for seed in MEASURED},
        "site_layer": layer,
        "dims": list(DIMS),
        "primary_dim": PRIMARY_DIM,
        "answer_rows": len(answer_rows),
        "jacobian_prompts": counted,
        "runs": results,
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
