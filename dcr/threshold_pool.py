"""Threshold pooling: solve  sum_i p_i (d_i - x)_+ = delta * P.

One chart has K scoring tokens with local difficulty d_i and judgement mass
p_i (1.0 for a tap, 0.5 at the head and 0.5 at the tail of a hold note under
the stable convention).  The chart score x is the unique solution of the
threshold equation; the closed form is

    x = max_{k: W_k > 0} (S_k - delta * P) / W_k

with d sorted descending, w_i = p_i c_i, W_k = sum_{j<=k} w_j,
S_k = sum_{j<=k} w_j d_j.  The operator is FP32; sort/cumsum/max are all
differentiable through autograd.

Public API
----------
threshold_pool(d, p, valid=None, delta=0.035, c=None)
    d, p: (C, K) float; valid: (C, K) bool; returns x (C,), active (C, K).
threshold_pool_segments(d, p, ptr, delta=0.035, c=None)
    d, p: (T,) concatenated; ptr: (C+1,) chart offsets.
chunked_chart_score(d, p, window_idx, delta=0.035, chunk_windows=24, c=None)
    One chart split into <=chunk_windows-window blocks; returns the
    P_c-weighted average of the per-block scores (long-chart evaluation).
"""
from __future__ import annotations

import torch

__all__ = [
    "threshold_pool",
    "threshold_pool_segments",
    "chunked_chart_score",
]

_EPS = 1e-12


def _f32(x: torch.Tensor) -> torch.Tensor:
    return x if x.dtype == torch.float32 else x.float()


def _delta_tensor(delta, n: int, device, dtype) -> torch.Tensor:
    if isinstance(delta, torch.Tensor):
        d = delta.to(device=device, dtype=dtype)
        return d.expand(n) if d.dim() == 0 else d
    return torch.full((n,), float(delta), device=device, dtype=dtype)


def threshold_pool(
    d: torch.Tensor,
    p: torch.Tensor,
    valid: torch.Tensor | None = None,
    delta=0.035,
    c: torch.Tensor | None = None,
    eps: float = _EPS,
):
    """Return (x, active, diag) for a dense (C, K) batch of scoring tokens.

    d       local token difficulty, (C, K) float
    p       judgement mass per token, (C, K) float (0.5/1.0/...)
    valid   optional (C, K) bool mask; invalid tokens are ignored
    delta   target loss rate (scalar or (C,)); the budget is delta * P
    c       optional per-token slope (scalar or (C, K)); default 1
    """
    if d.dim() != 2 or p.shape != d.shape:
        raise ValueError("d and p must both be (C, K) with the same shape")
    d = _f32(d)
    p = _f32(p)
    if valid is None:
        valid = p > 0
    else:
        valid = valid.to(device=p.device).bool()
    p = torch.where(valid & (p > 0), p, torch.zeros_like(p))
    if c is not None:
        c = _f32(c) if isinstance(c, torch.Tensor) else float(c)
        w = p * c
    else:
        w = p
    w = torch.where(p > 0, w, torch.zeros_like(w))

    n = d.size(0)
    P = p.sum(dim=1)
    T = _delta_tensor(delta, n, d.device, d.dtype) * P

    d_sorted, order = torch.sort(d, dim=1, descending=True, stable=True)
    w_sorted = torch.gather(w, 1, order)
    W = torch.cumsum(w_sorted, dim=1)
    S = torch.cumsum(w_sorted * d_sorted, dim=1)
    cand = (S - T[:, None]) / W.clamp_min(eps)
    cand = torch.where(W > 0, cand, torch.full_like(cand, -float("inf")))
    x = cand.max(dim=1).values

    invalid = P <= 0
    x = torch.where(invalid, torch.zeros_like(x), x)
    active = (p > 0) & (d > x[:, None])

    with torch.no_grad():
        n_tok = (p > 0).sum(dim=1)
        n_act = active.sum(dim=1)
        p_act = (p * active.to(p.dtype)).sum(dim=1)
        notemean = torch.where(
            invalid, torch.zeros_like(P), (p * d).sum(dim=1) / P.clamp_min(eps)
        )
        diag = {
            "P": P.detach(),
            "T": T.detach(),
            "x": x.detach(),
            "invalid": invalid.detach(),
            "n_tokens": n_tok.detach(),
            "n_active_tokens": n_act.detach(),
            "active_note_mass": p_act.detach(),
            "active_token_frac": (n_act / n_tok.clamp_min(1)).detach(),
            "active_note_frac": (p_act / P.clamp_min(eps)).detach(),
            "x_minus_notemean": (x - notemean).detach(),
            "all_active": ((n_act == n_tok) & (n_tok > 0)).detach(),
        }
    return x, active, diag


def threshold_pool_segments(
    d: torch.Tensor,
    p: torch.Tensor,
    ptr,
    delta=0.035,
    c: torch.Tensor | None = None,
):
    """Ragged version: d, p are (T,) and ptr is (C+1,) chart offsets.

    This is a convenience wrapper (Python loop over charts).  For large
    batches and the Stage A probe, pad into chunks and call threshold_pool.
    """
    if d.dim() != 1 or p.shape != d.shape:
        raise ValueError("d and p must both be (T,) with the same shape")
    ptr = [int(v) for v in (ptr.tolist() if isinstance(ptr, torch.Tensor) else ptr)]
    if len(ptr) < 2:
        raise ValueError("ptr must have at least two entries")
    if c is not None and not isinstance(c, torch.Tensor):
        c = torch.as_tensor(float(c), device=d.device, dtype=d.dtype)
    xs, acts, diags = [], [], []
    for a, b in zip(ptr[:-1], ptr[1:]):
        if b < a:
            raise ValueError("ptr must be non-decreasing")
        if b == a:
            x = torch.zeros((), device=d.device, dtype=d.dtype)
            act = torch.zeros(0, device=d.device, dtype=torch.bool)
            diags.append({"P": torch.zeros((), device=d.device, dtype=d.dtype),
                          "invalid": torch.ones((), device=d.device, dtype=torch.bool)})
        else:
            cc = None
            if c is not None:
                cc = c[a:b].unsqueeze(0) if c.dim() == 1 else c
            x, act, dg = threshold_pool(
                d[a:b].unsqueeze(0), p[a:b].unsqueeze(0), None, delta, cc
            )
            x, act = x[0], act[0]
            diags.append({k: (v[0] if torch.is_tensor(v) and v.dim() > 0 else v)
                          for k, v in dg.items()})
        xs.append(x)
        acts.append(act)
    return torch.stack(xs), torch.cat(acts), diags


def chunked_chart_score(
    d: torch.Tensor,
    p: torch.Tensor,
    window_idx: torch.Tensor,
    delta=0.035,
    chunk_windows: int = 24,
    c: torch.Tensor | None = None,
):
    """P_c-weighted average of per-block threshold scores for one chart.

    d, p, window_idx: (T,) scoring tokens of one chart.  Consecutive blocks
    of chunk_windows 16 s windows are scored independently and combined as
    sum_c P_c x_c / sum_c P_c (the long-chart evaluation rule).
    """
    if d.dim() != 1 or p.shape != d.shape or window_idx.shape != d.shape:
        raise ValueError("d, p, window_idx must all be (T,)")
    if chunk_windows <= 0:
        raise ValueError("chunk_windows must be positive")
    if c is not None and not isinstance(c, torch.Tensor):
        c = torch.as_tensor(float(c), device=d.device, dtype=d.dtype)
    block = (window_idx.to(d.device) // int(chunk_windows)).to(torch.long)
    uniq = torch.unique(block, sorted=True)
    xs, ps = [], []
    for b in uniq.tolist():
        m = block == b
        dd, pp = d[m], p[m]
        if float(pp.sum()) <= 0:
            continue
        cc = None
        if c is not None:
            cc = c[m].unsqueeze(0) if c.dim() == 1 else c
        x, _act, _dg = threshold_pool(dd.unsqueeze(0), pp.unsqueeze(0), None, delta, cc)
        xs.append(x[0])
        ps.append(pp.sum())
    P = torch.stack(ps).sum() if ps else d.new_zeros(())
    if not xs or float(P) <= 0:
        return d.new_zeros(()), []
    x_all = torch.stack(xs)
    p_all = torch.stack(ps)
    return (x_all * p_all).sum() / P.clamp_min(_EPS), [
        (float(xc), float(pc)) for xc, pc in zip(x_all, p_all)
    ]
