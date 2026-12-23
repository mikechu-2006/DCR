"""ACC-conditioned scores and within-player objectives for the local CNN."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from dcr.cnn_history import _require


def performance(r: Tensor, mass: Tensor, budget: Tensor, power: int) -> Tensor:
    """Solve mean_mass(relu(r - score) ** power) = 1 - ACC per play.

    Each row represents one observed play. A chart may occur at multiple
    budgets. The implicit first derivative flows only to the local scores.
    A linear hinge takes the strict active set at a knot.
    """
    if (power not in (1, 2) or r.ndim != 2 or r.shape != mass.shape
            or budget.shape != (r.size(0),) or not r.numel()):
        raise ValueError("Expected power 1 or 2, [N,T] scores and mass, [N] budgets")
    dtype = torch.float64 if r.dtype == torch.float64 else torch.float32
    r = r.to(dtype)
    with torch.no_grad():
        mass = mass.to(dtype)
        budget = budget.to(dtype)[:, None]
        total = mass.sum(1, keepdim=True)
        use = mass > 0
        target = budget * total
        radius = budget if power == 1 else budget.sqrt()
        lo = r.masked_fill(~use, math.inf).amin(1, keepdim=True) - radius
        hi = r.masked_fill(~use, -math.inf).amax(1, keepdim=True)
        for _ in range(64 if dtype == torch.float64 else 32):
            mid = (lo + hi) * 0.5
            excess = (r - mid).relu()
            if power == 2:
                excess = excess.square()
            above = (mass * excess).sum(1, keepdim=True) > target
            lo = torch.where(above, mid, lo)
            hi = torch.where(above, hi, mid)
        root = (lo + hi) * 0.5
        strength = mass * ((r > root) if power == 1 else (r - root).relu())
        denom = strength.sum(1, keepdim=True)
        _require((mass >= 0).all() & torch.isfinite(total).all()
                 & (budget > 0).all() & (budget <= 1).all()
                 & (denom > 0).all() & torch.isfinite(denom).all()
                 & torch.isfinite(root).all() & torch.isfinite(r).all(),
                 "Invalid onset mass, ACC budget or local score")
        weights = strength / denom
    score = root[:, 0]
    if torch.is_grad_enabled() and r.requires_grad:
        score = score + (weights * (r - r.detach())).sum(1)
    return score


@torch.no_grad()
def _location(scores: Tensor, member: Tensor, size: Tensor, objective: str, tau: float) -> Tensor:
    """Fit one independent location per sampled segment, holding scores fixed."""
    # Only four groups of up to six scores in the P4 sampler. Dense masking
    # avoids dynamic GPU indexing and host reads of segment boundaries.
    center = (member * scores).sum(1) / size
    if objective == "variance":
        return center
    residual = scores[None, :] - center[:, None]
    lo = residual.masked_fill(~member, math.inf).amin(1)
    hi = residual.masked_fill(~member, -math.inf).amax(1)
    for _ in range(64 if scores.dtype == torch.float64 else 32):
        mid = (lo + hi) * 0.5
        grad = (member * torch.tanh((residual - mid[:, None]) / (2 * tau))).sum(1)
        # Stop narrowing a group when the summed gradient is exactly zero.
        lo = torch.where(grad >= 0, mid, lo)
        hi = torch.where(grad <= 0, mid, hi)
    return center + (lo + hi) * 0.5


def group_loss(scores: Tensor, group: Tensor, group_size: Tensor, objective: str, tau: float) -> Tensor:
    """Average the profiled loss divided by k-1 over sampled player segments.

    Group IDs are zero-based. Repeated draws of a segment have separate IDs.
    Logistic uses the fitted location and 4*tau**2 times the excess NLL over
    its minimum. This agrees with the squared residual to second order.
    The envelope theorem permits a detached optimum for both objectives.
    """
    if (scores.ndim != 1 or scores.shape != group.shape or group_size.ndim != 1
            or not scores.numel() or not group_size.numel()
            or group.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected [N] scores and integer group IDs, [G] group sizes")
    if objective not in ("variance", "logistic"):
        raise ValueError("Unknown within-segment objective")
    if objective == "logistic" and not (math.isfinite(tau) and tau > 0):
        raise ValueError("Logistic scale must be finite and positive")
    scores = scores.to(torch.float64 if scores.dtype == torch.float64 else torch.float32)
    size = group_size.to(scores.dtype)
    member = torch.arange(size.numel(), device=scores.device)[:, None] == group
    _require((size >= 2).all() & (member.sum(1) == size).all()
             & member.any(0).all() & torch.isfinite(scores).all(),
             "Expected finite scores and at least two entries in every group")
    center = _location(scores, member, size, objective, tau)
    error = scores - center[group]
    if objective == "variance":
        cost = error.square()
    else:
        # 2 log cosh(z / 2) evaluated without cancellation near zero or
        # overflow on outliers. Both torch.where branches are evaluated.
        z = error.abs() / tau
        small = 2 * torch.log1p(2 * torch.sinh(z.clamp_max(1) / 4).square())
        large = z + 2 * (F.softplus(-z) - math.log(2))
        cost = (4 * tau**2) * torch.where(z < 1, small, large)
    return (cost / (size[group] - 1)).sum() / size.numel()
