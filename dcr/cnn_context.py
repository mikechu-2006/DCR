"""Experimental current-pattern queries over disjoint past context.

The query is local and bidirectional. Only the key/value bank is causal.
No training entry points or defaults of the archived A-E models are changed.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from dcr.cnn_history import LocalCNN, square_threshold


class CrossBlock(nn.Module):
    """Pre-norm attention and feedforward layers, without mixing queries."""

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64))
        self.key = nn.Linear(64, 64)
        self.value = nn.Linear(64, 64)
        self.out = nn.Linear(64, 64)
        self.ffn = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))

    def forward(self, q, bank, mask):
        def heads(t):
            return t.unflatten(-1, (4, 16)).transpose(1, 2)

        a = F.scaled_dot_product_attention(
            heads(self.query(q)), heads(self.key(bank)), heads(self.value(bank)), attn_mask=mask
        )
        q = q + self.out(a.transpose(1, 2).flatten(2))
        return q + self.ffn(q)


class ContextReader(nn.Module):
    """Two cross-attention layers. Values are independent of earlier tokens."""

    def __init__(self, horizon=60, *, fixed_query=False, use_age=True):
        super().__init__()
        if horizon is not None and horizon < 8:
            raise ValueError("Use at least 8 seconds, or None for the whole past")
        self.horizon = horizon
        self.fixed_query = fixed_query
        self.use_age = use_age
        # Non-overlapping strides reduce 100 Hz to 1 Hz. The last convolution
        # makes an independent representation for each complete 4 s window.
        self.writer = nn.Sequential(
            nn.Conv1d(12, 48, 5, 5), nn.GELU(),
            nn.Conv1d(48, 64, 5, 5), nn.GELU(),
            nn.Conv1d(64, 64, 4, 4), nn.GELU(),
            nn.Conv1d(64, 64, 4),
        )
        self.query = nn.Linear(96, 64)
        self.keys = nn.LayerNorm(64)
        self.age_bias = nn.Embedding(40, 4)
        nn.init.zeros_(self.age_bias.weight)
        self.layers = nn.ModuleList([CrossBlock(), CrossBlock()])

    def write(self, raw):
        return self.keys(self.writer(raw).transpose(1, 2))

    def forward(self, h, raw, lengths):
        b, n, _ = h.shape
        q_count = n // 10
        if raw.size(-1) < 400:
            return h.new_zeros((b, q_count, 64))
        bank = self.write(raw)
        valid = torch.arange(n, device=h.device)[None, :] * 2 < lengths[:, None]
        summed = (h * valid[..., None]).unflatten(1, (q_count, 10)).sum(2)
        count = valid.unflatten(1, (q_count, 10)).sum(2).clamp_min(1)
        local = summed / count[..., None]
        q = self.query(torch.zeros_like(local) if self.fixed_query else local)

        # Queries are independent. Bound the mask on long charts and skip
        # windows which are masked for the entire chunk, preserving absolute age.
        parts = []
        for start in range(0, q_count, 256):
            stop = min(start + 256, q_count)
            left = 0 if self.horizon is None else max(0, start // 5 - int(self.horizon))
            right = max(1, (stop - 1) // 5 - 6)
            parts.append(self.read(q[:, start:stop], bank[:, left:right], start, left, lengths))
        return torch.cat(parts, dim=1)

    def read(self, q, bank, first_query, first_key, lengths):
        # Times are in 200 ms units. A window [e-4, e) is available at b
        # only if it lies entirely inside [b-horizon, b-3) in seconds.
        start = torch.arange(q.size(1), device=q.device) + first_query
        end = 5 * (4 + first_key + torch.arange(bank.size(1), device=q.device))
        age = start[:, None] - end[None, :]
        allowed = age >= 15
        if self.horizon is not None:
            allowed &= age + 20 <= 5 * self.horizon
        index = (4 * torch.log2(age.clamp_min(1).float() / 5)).long().clamp(0, 39)
        bias = self.age_bias(index).permute(2, 0, 1).to(q.dtype)
        if not self.use_age:
            bias = torch.zeros_like(bias)
        # Append a null K/V only for empty prefixes to avoid all-masked rows.
        has_context = allowed.any(1)
        mask = F.pad(bias.masked_fill(~allowed, -torch.inf), (0, 1))
        mask[:, :, -1] = torch.where(has_context, -torch.inf, 0.)
        bank = F.pad(bank, (0, 0, 0, 1))
        for layer in self.layers:
            q = layer(q, bank, mask)
        keep = has_context[None, :] & (start[None, :] * 20 < lengths[:, None])
        return q * keep[..., None]


class ContextCNN(nn.Module):
    """Start exactly at A. Retrieved context modulates a nonlinear local layer."""

    def __init__(self, horizon=60, *, fixed_query=False, use_age=True, scale=.1):
        super().__init__()
        self.local = LocalCNN()
        self.history = ContextReader(horizon, fixed_query=fixed_query, use_age=use_age)
        if scale <= 0:
            raise ValueError("Positive threshold scale required")
        self.scale = scale
        self.project = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 32, bias=False))
        self.gain = nn.Linear(64, 32, bias=False)
        self.up = nn.Linear(32, 96, bias=False)
        nn.init.zeros_(self.gain.weight)

    def forward(self, x, hist, p, lengths, *, local_features=None, return_details=False):
        if p.size(1) % 10 or hist.shape != (p.size(0), 12, p.size(1) * 2):
            raise ValueError("Expected one history frame per 10 ms, padded to 200 ms")
        h, d = self.local(x, lengths) if local_features is None else local_features
        c = self.history(h, hist, lengths)
        gain = torch.tanh(self.gain(c)).unsqueeze(2)
        z = self.project(h).unflatten(1, (c.size(1), 10))
        update = self.up((F.gelu(z * (1 + gain)) - F.gelu(z)).flatten(1, 2))
        s = F.linear(update, self.local.head.weight).squeeze(-1).to(d.dtype)
        valid = torch.arange(p.size(1), device=p.device)[None, :] * 2 < lengths[:, None]
        s = s * valid
        r = d + s
        score, w = square_threshold(r, p, delta=self.scale**2)
        if return_details:
            return score, dict(h=h, d=d, s=s, r=r, w=w, m=c)
        return score
