"""Rank the language model's attention heads and MLP neurons by how much the answer needs them.

context.md §8.6 prunes SmolVLM before aligning it, and keeps in every block the components
the answer's loss moves with most: Michel et al.'s head importance, taken of MLP neurons
too (`taskalign.analysis.components` says what was decided here and not in the paper). This
measures it once, on the pretrained weights, over 1,024 questions drawn at random from the
training split. Every pruned run takes its masks from the file this writes, so the runs that
keep the same share are missing the same parts.

Whether 1,024 questions are enough is read beside it: the importance is also taken over
each half of them, and the masks the two halves choose are compared at every share §8.6
tries. The closer the halves agree, the less the choice depends on which questions were
drawn; how close is close enough is not decided. The halves' scores are filed too, so that
a share tried later can be compared the same way without measuring again.

The scores are filed as a tensor file, `analyses/rank-components.pt`, and what is read off
them as JSON beside it. Under $TASKALIGN_DEBUG (a trial) a few questions stand in, and both
files go under `analyses/debug/`.
"""

from __future__ import annotations

from itertools import islice

import torch

from taskalign.analysis import (
    BATCH,
    IMPORTANCE_QUESTIONS,
    IMPORTANCE_SEED,
    KEPT_SHARES,
    MODEL,
    analysis_path,
    component_importance,
    keep_masks,
    kept_variant,
)
from taskalign.config import cfg
from taskalign.data import build_gqa_dataloader
from taskalign.models import build_smolvlm
from taskalign.utils import save_json

QUESTIONS = 2 * BATCH if cfg.debug else IMPORTANCE_QUESTIONS
OUT_PATH  = analysis_path(__file__)


def overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """The share of the components one mask keeps that the other keeps too."""
    return ((a & b).sum() / a.sum()).item()


if __name__ == "__main__":
    vlm, processor = build_smolvlm("500M")
    vlm = vlm.to(cfg.device).eval()
    if vlm.checkpoint != MODEL:
        raise SystemExit(f"The runs start from {MODEL}, and this built {vlm.checkpoint}.")

    loader = build_gqa_dataloader(
        cfg.gqa.train_questions,
        images_dir=cfg.gqa.images,
        processor=processor,
        batch_size=BATCH,
        shuffle=True,
        with_labels=True,
    )
    # The loader draws its order from the global generator when it starts.
    torch.manual_seed(IMPORTANCE_SEED)
    importance, halves, question_ids = component_importance(
        vlm, islice(loader, QUESTIONS // BATCH)
    )
    if len(question_ids) != QUESTIONS:
        raise SystemExit(f"{len(question_ids)} questions were measured, not {QUESTIONS}.")

    agreement = {
        kept_variant(share): {
            name: overlap(keep_masks(first, share), keep_masks(second, share))
            for name, first, second in zip(importance._fields, *halves, strict=True)
        }
        for share in KEPT_SHARES
    }
    print(f"{MODEL} · {len(question_ids):,} questions · {cfg.device}\n")
    print("components kept by both halves of the questions")
    for variant, shared in agreement.items():
        print(f"{variant:>10}  " + "  ".join(f"{k} {v:.1%}" for k, v in shared.items()))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "heads": importance.heads,
            "neurons": importance.neurons,
            "halves": [half._asdict() for half in halves],
            "question_ids": question_ids,
            "seed": IMPORTANCE_SEED,
            "model": MODEL,
        },
        OUT_PATH.with_suffix(".pt"),
    )
    save_json({
        "model": MODEL,
        "questions": len(question_ids),
        "seed": IMPORTANCE_SEED,
        "halves_agree": agreement,
        "heads": importance.heads.tolist(),
    }, OUT_PATH)
    print(f"\nwritten: {OUT_PATH} and {OUT_PATH.with_suffix('.pt').name}")
