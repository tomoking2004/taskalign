"""Read what pruning does to the baseline, at each share kept, before anything is aligned.

context.md §8.6 trains the baseline at seed 42 on the whole model and with 75, 50, 25 and
12.5% of every block's heads and neurons (`sweep.py limit`). Two things are read from each:
the accuracy, and how hard the answer leans on layer 16's last prompt token — the relative
sensitivity, measured as `probe_pruning.py` measures it. The second is §8.6's check that
pruning took redundancy away: a model with fewer spare parts should lean on the site more.

These are the grounds of `PRUNED_SHARE`, the share the arms are trained at. It was fixed
from them by judgement (2026-12-23), after the rule fixed beforehand — the smallest share
whose accuracy holds — had chosen none; so this files what was seen and chooses nothing.
"""

from __future__ import annotations

from train4all.utils import empty_cuda_cache

from taskalign.analysis import (
    BATCH,
    DIMS,
    KEPT_SHARES,
    MODEL,
    PRIMARY_DIM,
    PROMPTS,
    SWEEP_SEEDS,
    TRIAL_PROMPTS,
    UNPRUNED,
    analysis_path,
    answer_token_rows,
    constrained_layer,
    jacobian_batches,
    kept_variant,
    load_for_jacobian,
    output_basis,
    pruning_at,
    reported_accuracy,
    require_checkpoints,
    require_pruned_to,
    run_id,
    sensitivities,
)
from taskalign.config import cfg
from taskalign.models import SmolVLMProcessor
from taskalign.utils import load_json, save_json

SEED     = SWEEP_SEEDS[0]
SHARES   = {UNPRUNED: None, **{kept_variant(share): share for share in KEPT_SHARES}}
PROMPTED = TRIAL_PROMPTS if cfg.debug else PROMPTS
OUT_PATH = analysis_path(__file__)


if __name__ == "__main__":
    for variant in SHARES:
        require_checkpoints((SEED,), variant, arms=("baseline",))
    layer, _ = constrained_layer("baseline", SEED, UNPRUNED)

    testdev = load_json(cfg.gqa.testdev_questions)
    answer_rows = answer_token_rows({entry["answer"] for entry in testdev.values()}, MODEL)
    batches = jacobian_batches(SmolVLMProcessor(), PROMPTED, BATCH)
    counted = sum(len(b["prompt_lens"]) for b in batches)
    print(f"baseline, seed {SEED} · site: layer {layer} · {counted} prompts\n")

    whole = reported_accuracy("baseline", SEED, UNPRUNED)
    results = {}
    for variant, share in SHARES.items():
        name = run_id("baseline", SEED, variant)
        vlm, weight, source = load_for_jacobian("baseline", SEED, layer, cfg.device, variant)
        if share is not None:
            require_pruned_to(vlm, pruning_at(share), name)
        span = output_basis(weight, answer_rows, max(DIMS))
        per_prompt, _ = sensitivities(vlm, batches, span, ())
        del vlm, weight
        empty_cuda_cache()
        accuracy = reported_accuracy("baseline", SEED, variant)
        results[variant] = {
            "run_id": name,
            "output_layer": source,
            "accuracy": accuracy,
            # To the evaluator's two decimals, which the subtraction would blur.
            "accuracy_change": round(accuracy - whole, 2),
            "sensitivity": {str(m): per_prompt[:, :m].mean().item() for m in DIMS},
        }
        print(f"{variant:>10}  {accuracy:.2f}%  {results[variant]['accuracy_change']:+.2f}pt  "
              + "  ".join(f"m={m} {v:.4f}" for m, v in results[variant]["sensitivity"].items()))

    save_json({
        "seed": SEED,
        "site_layer": layer,
        "dims": list(DIMS),
        "primary_dim": PRIMARY_DIM,
        "answer_rows": len(answer_rows),
        "jacobian_prompts": counted,
        "shares": results,
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
