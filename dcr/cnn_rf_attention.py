"""Bidirectional, chart-local attention between residual blocks 6 and 7 of the P4 CNN."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class _FlashWindow(torch.autograd.Function):
    """PyTorch 2.11 CUDA FlashAttention with identical windows in both passes."""

    @staticmethod
    def forward(ctx, q, k, v, cu, maximum, radius):
        out, lse, rng, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu, cu, maximum, maximum, 0., False, False,
            window_size_left=radius, window_size_right=radius,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu, rng, unused)
        ctx.maximum, ctx.radius = maximum, radius
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, cu, rng, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad.contiguous(), q, k, v, out, lse, cu, cu, ctx.maximum, ctx.maximum,
            0., False, rng, unused, window_size_left=ctx.radius, window_size_right=ctx.radius,
        )
        return dq, dk, dv, None, None, None


def _flash(q, k, v, valid, radius):
    # Packed [all real tokens, heads, dim]. Each chart has its own sequence
    # boundary even in a multi-chart batch and even when the chart is short.
    b, t = valid.shape
    cu = F.pad(valid.sum(1).cumsum(0, dtype=torch.int32), (1, 0))
    idx = valid.flatten().nonzero().flatten()
    packed = [a.flatten(0, 1).index_select(0, idx) for a in (q, k, v)]
    out = _FlashWindow.apply(*packed, cu, t, radius)
    return q.new_zeros(b*t, 4, 24).index_copy_(0, idx, out).view_as(q)


def _chunk(q, k, v, valid, positions, start, stop, radius):
    left, right = max(0, start - radius), min(k.size(1), stop + radius)
    lag = positions[start:stop, None] - positions[None, left:right]
    allowed = (lag.abs() <= radius) & valid[:, None, left:right]
    out = F.scaled_dot_product_attention(
        q[:, start:stop].transpose(1, 2), k[:, left:right].transpose(1, 2),
        v[:, left:right].transpose(1, 2), attn_mask=allowed[:, None],
    )
    return out.transpose(1, 2).masked_fill(~valid[:, start:stop, None, None], 0)


def _chunked(q, k, v, valid, radius, chunk=256):
    """FP32/FP64 reference path with both halos and bounded saved activations."""
    b, t = valid.shape
    positions = torch.arange(t, device=q.device)
    chunk = min(chunk, max(1, 2**21 // (b * min(t, chunk + 2*radius))))
    blocks = []
    for start in range(0, t, chunk):
        args = q, k, v, valid, positions, start, min(start+chunk, t), radius
        if torch.is_grad_enabled() and t > chunk:
            blocks.append(checkpoint(_chunk, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            blocks.append(_chunk(*args))
    return torch.cat(blocks, dim=1)


def _rotate(x, cos, sin):
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even*cos - odd*sin, even*sin + odd*cos), -1).flatten(-2).to(x.dtype)


class RawAttention(nn.Module):
    """Four 24-wide RoPE heads, optional fixed 20-channel bypass, identity at initialization."""

    def __init__(self, radius: int, use_raw: bool, mean, std):
        super().__init__()
        if not isinstance(radius, int) or radius < 1:
            raise ValueError("Expected a positive integer window radius")
        self.radius, self.use_raw = radius, use_raw
        mu, sigma = [torch.as_tensor(x, dtype=torch.float32).detach().clone() for x in (mean, std)]
        if (mu.shape != (20,) or sigma.shape != (20,) or not torch.isfinite(mu).all()
                or not torch.isfinite(sigma).all() or (sigma < 0).any()):
            raise ValueError("Expected 20 finite means and nonnegative standard deviations")
        self.register_buffer("mean", mu)
        self.register_buffer("std", sigma.clamp_min(1e-6))
        self.register_buffer("freq", 10000. ** (-torch.arange(12, dtype=torch.float32)/12),
                             persistent=False)
        self.norm1 = nn.LayerNorm(96)
        self.qkv = nn.Linear(96, 288)
        self.out = nn.Linear(96, 96)
        self.ffn = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 192), nn.GELU(), nn.Linear(192, 96))
        for layer in (self.out, self.ffn[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def raw_features(self, x, lengths):
        """Preserve both 10 ms frames in time-major order. The last half can be padding."""
        valid = torch.arange(x.size(2), device=x.device)[None, :] < lengths[:, None]
        y = ((x - self.mean[:, None]) / self.std[:, None]).masked_fill(~valid[:, None], 0.)
        y = y.transpose(1, 2).reshape(x.size(0), -1, 40)
        return F.pad(y * math.sqrt(96/40), (0, 56))

    def _prepare(self, h, x, lengths):
        b, t, d = h.shape
        if d != 96 or lengths.shape != (b,) or (self.use_raw and x.shape != (b, 20, 2*t)):
            raise ValueError("Expected 96-dimensional tokens and a 20-channel raw chart at twice their rate")
        positions = torch.arange(t, device=h.device)
        valid = positions[None, :] * 2 < lengths[:, None]
        z = self.norm1(h.masked_fill(~valid[..., None], 0))
        if self.use_raw:
            z = (z + self.raw_features(x, lengths)) * math.sqrt(.5)
        q, k, v = self.qkv(z).view(b, t, 3, 4, 24).unbind(2)
        theta = positions[:, None, None] * self.freq
        cos, sin = theta.cos(), theta.sin()
        return _rotate(q, cos, sin), _rotate(k, cos, sin), v, valid, z

    def forward(self, h, x, lengths):
        q, k, v, valid, _ = self._prepare(h, x, lengths)
        kernel = _flash if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) else _chunked
        a = kernel(q, k, v, valid, self.radius)
        y = (h + self.out(a.flatten(2))).masked_fill(~valid[..., None], 0.)
        return (y + self.ffn(y)).masked_fill(~valid[..., None], 0.)

    @torch.no_grad()
    def describe(self, h, x, lengths):
        """Sample at most 32 uniformly spaced real queries for attention diagnostics."""
        q, k, _, valid, z = self._prepare(h, x, lengths)
        seq, token = valid.nonzero(as_tuple=True)
        n = token.numel()
        sample = torch.linspace(0, n-1, min(32, n), device=h.device).round().long()
        seq, token = seq[sample], token[sample]
        lag = torch.arange(-self.radius, self.radius + 1, device=h.device)
        idx = token[:, None] + lag
        mask = (idx >= 0) & (idx*2 < lengths[seq, None])
        keys = k[seq[:, None], idx.clamp(0, h.size(1)-1)]
        logits = (q[seq, token][:, None].float() * keys.float()).sum(-1) / math.sqrt(24)
        weights = logits.masked_fill(~mask[..., None], -torch.inf).softmax(dim=1)
        return dict(z_rms=z[valid].float().square().mean().sqrt().item(),
                    entropy_nats=-(weights * weights.clamp_min(1e-30).log()).sum(1).mean().item(),
                    mass_gt_2p58s=weights[:, lag.abs() > 129].sum(1).mean().item(),
                    mass_gt_8s=weights[:, lag.abs() > 400].sum(1).mean().item())
