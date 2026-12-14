"""Pairwise comparisons, shared by the alignment loss, the metrics and the analyses.

Two kinds: between the rows of a batch, and between two subspaces.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import torch
import torch.nn.functional as F

__all__ = ["mean_principal_cosine", "pairwise_cosine", "pairwise_equal", "principal_cosines"]


def pairwise_cosine(features: torch.Tensor) -> torch.Tensor:
    """`(N, N)` cosine similarities between the rows of `features`, in float32.

    Autocast is switched off around the Gram matrix deliberately: it routes matmul to
    bf16, which would undo the `.float()` below and return cosines good to only two or
    three decimal digits. Both callers need far finer — the contrastive loss scales these
    by its logit scale (1/0.07, about 14, at the start) before a logsumexp, and
    `separation_d` is a difference of cosine means that the arms are compared on.
    """
    with torch.autocast(features.device.type, enabled=False):
        z = F.normalize(features.float(), dim=-1)
        return z @ z.t()


def pairwise_equal(labels: Sequence[Hashable], device: torch.device) -> torch.Tensor:
    """`(N, N)` bool: whether rows `i` and `j` carry the same label."""
    ids: dict[Hashable, int] = {}
    codes = torch.tensor([ids.setdefault(label, len(ids)) for label in labels], device=device)
    return codes[:, None] == codes[None, :]


def principal_cosines(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The cosines of the principal angles between two subspaces, each `(H, m)` orthonormal.

    All 1 for one subspace, falling as the two part; context.md reads their mean. Taken in
    float64, where the singular values of `a^T b` are good to far below the differences
    read between them, and clamped at 1, which rounding can step past.
    """
    return torch.linalg.svdvals(a.double().T @ b.double()).clamp(max=1.0)


def mean_principal_cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """The mean of `principal_cosines`: how close two subspaces are, read as one number."""
    return principal_cosines(a, b).mean().item()
