"""Ask how hard the readout leans on the site, and whether alignment changed that.

context.md §A.4's first two stages answered where the aligned structure sits and could not
answer whether the model uses it. The two readings they left open — neutral and bypassed —
differ in *dependence*: bypass means the answer came to rely on the constrained site less,
neutrality means it did not. The second stage already computes the quantity that separates
them and throws it away, because orthonormalising a pulled-back direction keeps its bearing
and discards its length.

The length is what this keeps. For one prompt and one answer direction `u`, the length of
the vector-Jacobian product `J^T u` is how far the readout moves along `u` per unit of
movement at the site, when the site moves along `J^T u` itself — the way that moves the
readout along `u` most. That number carries units from both ends, and alignment is free to
have changed either — a run whose site vectors are simply shorter would look less
depended-upon without anything about the computation having changed. So it is reported as
a **relative sensitivity**,

    e = |J^T u| * |h| / |r|

— the relative movement of the readout along `u` produced by a relative movement of the
site. A one percent nudge at the site, along `J^T u`, moves the readout along `u` by `e`
percent of the readout's length.

**The lengths are averaged, not the vectors.** The second stage averages the gradient
vectors over prompts because it wants one subspace; the mean of vectors that disagree in
direction is short, which is a statement about agreement rather than about magnitude.
Dependence is a magnitude, so the norms are taken first and averaged after.

**The prompt count is checked rather than assumed.** The second stage averaged over 64
prompts without showing that 64 was enough. Both quantities are reported at prefixes of the
same prompt set, so a reader can see whether they had settled — the sensitivity by its
running mean, and the second stage's own subspace by the cosine between the prefix's mean
direction and the full one.

The measurement itself (`sensitivities`) lives in `taskalign.analysis.jacobian`, because
§8.5's third step reads its own runs by it.

Reads the reported runs, or with `retake` the runs that retake them at five seeds
(context.md §8), and files the latter under `analyses/retake/`.
"""

from __future__ import annotations

from statistics import mean
from typing import Any

import torch
import torch.nn.functional as F
from train4all.utils import empty_cuda_cache

from taskalign.analysis import (
    ARMS,
    CHECKPOINT_NAME,
    MODEL,
    analysis_path,
    answer_token_rows,
    chosen_runs,
    interval,
    jacobian_batches,
    load_for_jacobian,
    output_basis,
    paired_difference,
    require_checkpoints,
    run_ids,
    sensitivities,
    site,
)
from taskalign.config import cfg
from taskalign.models import build_smolvlm
from taskalign.utils import load_json, save_json

# The widths the first two stages swept, so dependence is read on the same axis as where
# the structure sits.
DIMS = (8, 32, 128)

# The prompts and batching the second stage used, so the two measurements describe the
# same linearisation.
PROMPTS = 64
BATCH   = 8

# Prefixes the running values are reported at, to show whether PROMPTS was enough.
PREFIXES = (8, 16, 32, 48, 64)

RUNS     = chosen_runs(__doc__)
SEEDS    = RUNS.seeds
OUT_PATH = analysis_path(__file__, RUNS)


def settled(running: dict[int, torch.Tensor]) -> list[float]:
    """How close the mean direction was to its final value, at each prefix."""
    final = running[max(PREFIXES)]
    return [
        F.cosine_similarity(running[n], final, dim=0).abs().mean().item()
        for n in PREFIXES
    ]


if __name__ == "__main__":
    require_checkpoints(SEEDS, RUNS.variant)
    layer, hidden_width = site(SEEDS, RUNS.variant)

    testdev = load_json(cfg.gqa.testdev_questions)
    answer_rows = answer_token_rows({entry["answer"] for entry in testdev.values()}, MODEL)
    _, processor = build_smolvlm("500M")
    batches = jacobian_batches(processor, PROMPTS, BATCH)
    counted = sum(len(b["prompt_lens"]) for b in batches)

    print(f"site: layer {layer}, {hidden_width} dimensions wide")
    print(f"{len(answer_rows):,} output-layer rows from the answer vocabulary")
    print(f"relative sensitivity averaged over {counted} prompts in {len(batches)} batches\n")

    results: dict[str, Any] = {}
    for arm in ARMS:
        results[arm] = {}
        for seed in SEEDS:
            vlm, weight, source = load_for_jacobian(arm, seed, layer, cfg.device, RUNS.variant)
            span = output_basis(weight, answer_rows, max(DIMS))
            per_prompt, running = sensitivities(vlm, batches, span, PREFIXES)
            del vlm
            empty_cuda_cache()

            entry: dict[str, Any] = {
                "output_layer": source,
                "by_dim": {
                    str(m): {
                        "sensitivity": per_prompt[:, :m].mean().item(),
                        "running": [per_prompt[:n, :m].mean().item() for n in PREFIXES],
                    }
                    for m in DIMS
                },
                "direction_settled": settled(running),
            }
            results[arm][str(seed)] = entry
            print(f"[{arm} seed{seed}] output layer: {source}")
            for m in DIMS:
                by = entry["by_dim"][str(m)]
                print(f"{f'm = {m}':>26}  sensitivity {by['sensitivity']:7.4f}"
                      f"   prefixes " + " ".join(f"{v:6.4f}" for v in by["running"]))
            print(f"{'direction settled':>26}  "
                  + " ".join(f"{v:5.3f}" for v in entry["direction_settled"])
                  + f"   ← prefixes {PREFIXES}\n")

    # ── the comparison the verdict rests on ──────────────────────────────────
    # Shorter for proposal than for baseline means the answer came to lean on the site
    # less, which is bypass. The same means the structure spread without the site losing
    # its hold, which is neutrality. Longer would mean alignment deepened the dependence,
    # and would have to be squared with §5.2's unmoved accuracy.
    summary = {
        arm: {
            str(m): mean(results[arm][str(s)]["by_dim"][str(m)]["sensitivity"] for s in SEEDS)
            for m in DIMS
        }
        for arm in ARMS
    }
    print(f"{'':>10}" + "".join(f"{f'm={m}':>14}" for m in DIMS))
    for arm in ARMS:
        print(f"{arm:>10}" + "".join(f"{summary[arm][str(m)]:>14.4f}" for m in DIMS))

    # Paired the way context.md §4.3 pairs everything: the ratio is taken within each
    # seed and the ratios averaged — the number the document's table carries. The
    # ratio of the mean sensitivities is close but not it, and printing that instead
    # would put two conventions behind one comparison.
    # Filed with their intervals: each aligned arm's change, and the gap between the two
    # changes (proposal − ablation), in percent.
    reference, *aligned = ARMS
    changes: dict[str, dict[str, dict[int, float]]] = {}
    for arm in aligned:
        print(f"\n{arm} relative to {reference} (ratio per seed, then averaged)")
        for m in DIMS:
            seeds = {
                s: 100 * (results[arm][str(s)]["by_dim"][str(m)]["sensitivity"]
                          / results[reference][str(s)]["by_dim"][str(m)]["sensitivity"] - 1)
                for s in SEEDS
            }
            changes.setdefault(str(m), {})[arm] = seeds
            print(f"  m = {m:>3}:  {mean(seeds.values()):+6.1f}%   seeds "
                  + " ".join(f"{v:+6.1f}%" for v in seeds.values()))
    intervals = {
        m: {arm: interval(by_seed) for arm, by_seed in by_arm.items()}
        | {"proposal_minus_ablation": paired_difference(by_arm["proposal"], by_arm["ablation"])}
        for m, by_arm in changes.items()
    }

    save_json({
        "run_ids": run_ids(RUNS),
        "checkpoint": CHECKPOINT_NAME,
        "site_layer": layer,
        "dims": list(DIMS),
        "answer_rows": len(answer_rows),
        "jacobian_prompts": counted,
        "prefixes": list(PREFIXES),
        "runs": results,
        "means": summary,
        "changes": intervals,
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH}")
