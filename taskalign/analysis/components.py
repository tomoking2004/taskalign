"""Which components of the language model to keep, and how far it can be pruned.

context.md §8.6 asks whether the answer stays independent of the aligned site once the
model has no spare parts to answer with. The parts are the query heads of each attention
layer and the neurons in the middle of each MLP. Three decisions about them are here, and
the reading of the runs that follow from them (`pruned_outcome`).

**What a component is worth** is Michel et al.'s head importance: the loss's derivative
with respect to a factor on the component's output, in absolute value question by question,
averaged over questions (`component_importance`). The paper prunes heads only and leaves
much of the measurement open, so these were decided here:

- *Neurons* are scored by the same quantity as heads.
- *The unit of attention is the query head*, although three of them share a key-value head:
  each has an output of its own to put a factor on.
- *The loss* is a question's mean over its answer's tokens, so that a long answer does not
  weigh more than a short one.
- *A factor covers every position of the sequence*, because a dropped component is gone
  from all of them. The positions are summed with their signs.
- *The model* is the pretrained one, before any training, in evaluation mode.
- *The questions* are 1,024, the count Minitron calibrates its pruning on, drawn at random
  from the whole of `train_balanced` with seed 0. The masks each half of them would
  choose are compared, to show whether they were enough.

**Every block keeps the same share**, the most important components first (`keep_masks`),
and of equals the one listed first, so that the same scores always give the same masks.
The share is rounded to whole components, halves up: of 15 heads, 75, 50, 25 and 12.5%
keep 11, 8, 4 and 2. Ranking within a block only is why the paper's normalisation by layer,
which rescales a layer as a whole, has nothing to do here.

**How far to prune** is read from one baseline at each share (`choose_share`): the smallest
share whose accuracy is not below the whole model's by more than the baseline moves when
only its seed changes. The rule was fixed before any of the runs, but for one case §8.6 has
yet to settle: accuracy that does not fall in the order of the shares.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, NamedTuple

import torch
from train4all.utils import empty_cuda_cache

from ..models import SmolVLM
from ..training import ARMS, Arm, Pruning
from ..utils import load_json
from .experiment import KEPT_SHARES, MODEL, UNPRUNED, analysis_path, kept_variant

__all__ = [
    "ACCURACY_MARGIN",
    "IMPORTANCE_QUESTIONS",
    "IMPORTANCE_SEED",
    "PRUNED_OUTCOMES",
    "Importance",
    "choose_share",
    "chosen_share",
    "component_importance",
    "keep_masks",
    "pruned_outcome",
    "pruning_at",
    "pruning_groups",
]

# The questions the importance is averaged over, and the seed they are drawn with.
IMPORTANCE_QUESTIONS = 1024
IMPORTANCE_SEED      = 0

# How far the baseline's accuracy moves when only its seed changes, in points: the range
# of the reported three (context.md §5.2).
ACCURACY_MARGIN = 1.14


class Importance(NamedTuple):
    """Each component's importance: `(D, A)` over heads and `(D, N)` over neurons."""

    heads: torch.Tensor
    neurons: torch.Tensor


def component_importance(
    vlm: SmolVLM, batches: Iterable[dict[str, Any]]
) -> tuple[Importance, tuple[Importance, Importance], list[str]]:
    """The importance over every question, over each half of them, and the questions' ids.

    The halves — every other question — are there to show whether the questions were enough:
    masks chosen from either should keep nearly the same components.
    """
    depth, n_heads, n_neurons = vlm.components
    sums = [
        Importance(torch.zeros(depth, n_heads, dtype=torch.float64),
                   torch.zeros(depth, n_neurons, dtype=torch.float64))
        for _ in range(2)
    ]
    counts = [0, 0]
    question_ids: list[str] = []
    for batch in batches:
        tensors = {
            key: batch[key].to(vlm.device)
            for key in ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask",
                        "labels")
            if key in batch
        }
        by_head, by_neuron = vlm.component_gradients(**tensors)
        half = (torch.arange(len(by_head)) + len(question_ids)) % 2
        for i in range(2):
            sums[i].heads.add_(by_head.abs().double().cpu()[half == i].sum(dim=0))
            sums[i].neurons.add_(by_neuron.abs().double().cpu()[half == i].sum(dim=0))
            counts[i] += int((half == i).sum())
        question_ids += batch["question_ids"]
    empty_cuda_cache()

    first, second = (
        Importance(s.heads / n, s.neurons / n) for s, n in zip(sums, counts, strict=True)
    )
    whole = Importance(
        (sums[0].heads + sums[1].heads) / sum(counts),
        (sums[0].neurons + sums[1].neurons) / sum(counts),
    )
    return whole, (first, second), question_ids


def keep_masks(scores: torch.Tensor, share: float) -> torch.Tensor:
    """True for the `share` of each row's components that score highest — `(D, C)` in and out.

    Ties go to the component listed first.
    """
    if not 0 < share <= 1:
        raise ValueError(f"The share kept must be above 0 and at most 1, got {share}.")
    kept = math.floor(share * scores.size(1) + 0.5)
    if kept < 1:
        raise ValueError(f"Keeping {share:.3g} of {scores.size(1)} components keeps none.")
    ranked = scores.argsort(dim=1, descending=True, stable=True)
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, ranked[:, :kept], True)


def pruning_at(share: float) -> Pruning:
    """The masks that keep `share`, from what `rank_components.py` filed."""
    path = analysis_path("rank_components.py").with_suffix(".pt")
    if not path.exists():
        raise SystemExit(f"{path} is not there. Run `python scripts/rank_components.py` first.")
    measured = torch.load(path, weights_only=False)
    if measured["model"] != MODEL:
        raise SystemExit(f"The importance was measured on {measured['model']}, not {MODEL}.")
    return Pruning(
        heads=keep_masks(measured["heads"], share),
        neurons=keep_masks(measured["neurons"], share),
        keep=share,
        source=f"|dL/dxi| on {MODEL}, over {len(measured['question_ids'])} questions drawn "
               f"from train_balanced (seed {measured['seed']})",
    )


def choose_share(accuracy: dict[str, float]) -> dict[str, Any]:
    """How far the model can be pruned, by the rule context.md §8.6 fixed beforehand.

    `accuracy` is each variant's baseline at the sweep's seed, the whole model's under
    `UNPRUNED`. The choice is left open — `share` is `None` — where the shares tried do not
    bracket the limit, and `reading` says which way to try next: above the largest share, or
    below the smallest. Where a larger share loses too much and a smaller one does not, the
    larger is passed over: §8.6 has yet to settle that case.
    """
    # To the evaluator's two decimals, or a drop of exactly the margin lands beyond it.
    drops = {
        share: round(accuracy[UNPRUNED] - accuracy[kept_variant(share)], 2)
        for share in KEPT_SHARES
    }
    within = [share for share, drop in drops.items() if drop <= ACCURACY_MARGIN]
    if not within:
        share, reading = None, "try_larger_shares"
    elif min(within) == min(KEPT_SHARES):
        share, reading = None, "try_smaller_shares"
    else:
        share, reading = min(within), "chosen"
    return {
        "margin": ACCURACY_MARGIN,
        "accuracy": accuracy,
        "drop": {kept_variant(share): drop for share, drop in drops.items()},
        "share": share,
        "reading": reading,
    }


def chosen_share() -> float:
    """The share `choose_pruning.py` chose, which the arms are trained and read at."""
    path = analysis_path("choose_pruning.py")
    if not path.exists():
        raise SystemExit(f"{path} is not there. Run `python scripts/choose_pruning.py` first.")
    choice = load_json(path)
    if choice["share"] is None:
        raise SystemExit(f"No share was chosen ({choice['reading']}; {path}).")
    return choice["share"]


def pruning_groups(share: float) -> tuple[tuple[str, tuple[Arm, ...]], ...]:
    """The runs §8.6 reads at each seed, by variant: the whole model's baseline and
    proposal, then the three arms pruned to `share`.
    """
    return ((UNPRUNED, ("baseline", "proposal")), (kept_variant(share), ARMS))


# The rows of §8.6's table, in its order.
PRUNED_OUTCOMES = (
    "falls",
    "kept_accuracy_up",
    "kept_accuracy_down",
    "kept_accuracy_undecided",
    "undecided",
)


def pruned_outcome(change: str, interaction: str, accuracy: dict[str, str]) -> str:
    """Which row of §8.6's table the intervals fall in, each given by its side of zero.

    `change` is the pruned proposal's relative sensitivity as a change from its baseline's,
    `interaction` that change less the whole model's, and `accuracy` holds the pruned
    model's `proposal_minus_baseline` and `proposal_minus_ablation`. A side is `above`,
    `below` or `across` (`statistics.side`). An `interaction` of `below` beside a `change` that
    is not goes to the last row with the undecided: §8.6 has yet to settle how to read it.
    """
    if change == "below":
        return "falls"
    if interaction != "above":
        return "undecided"
    if accuracy["proposal_minus_baseline"] == accuracy["proposal_minus_ablation"] == "above":
        return "kept_accuracy_up"
    if accuracy["proposal_minus_baseline"] == "below":
        return "kept_accuracy_down"
    return "kept_accuracy_undecided"
