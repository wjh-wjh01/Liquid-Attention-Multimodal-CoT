"""Optional objectives for curated targets. No labels are inferred from answers."""

import torch
from torch.nn import functional as F


def superposition(predicted, teachers, weights):
    """[...,d], [...,K,d], [...,K]. Caller supplies aligned times only."""
    if (
        teachers.shape[:-1] != weights.shape
        or teachers.shape[:-2] != predicted.shape[:-1]
        or teachers.size(-1) != predicted.size(-1)
    ):
        raise ValueError("teacher dimensions disagree")
    if (weights < 0).any() or not torch.allclose(weights.sum(-1), torch.ones_like(weights[..., 0])):
        raise ValueError("expected a convex mixture")
    target = (teachers.detach() * weights.unsqueeze(-1)).sum(-2)
    return (predicted - target).square().sum(-1).mean()


def grounding(attention, indices, target):
    """KL for one annotated modality at one time. Head and slot means."""
    p = attention.mean((0, 1))[indices]
    if (
        target.shape != p.shape
        or (target < 0).any()
        or not torch.isclose(target.sum(), p.new_tensor(1.0))
    ):
        raise ValueError("invalid grounding target")
    if p.sum() <= 0 or ((target > 0) & (p <= 0)).any():
        raise ValueError("target outside attention support")
    return F.kl_div((p / p.sum()).clamp_min(1e-30).log(), target, reduction="sum")


def roughness(path, score_weight=1.0):
    """Piecewise-linear quadrature for an accepted trajectory."""
    if len(path) < 2 or score_weight < 0:
        raise ValueError("invalid path or negative score weight")
    total = 0
    for (t, (h, s)), (u, (g, r)) in zip(path, path[1:]):
        if u <= t:
            raise ValueError("non-increasing times")
        total += ((g - h).square().sum() + score_weight * (r - s).square().sum()) / (u - t)
    return total
