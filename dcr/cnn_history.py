"""Full-chart local CNN and four optional strictly past memory paths.

All time indices use the chart origin. Inputs are padded to a multiple of 20
frames, lengths count real 100 Hz frames, and p counts onsets at 50 Hz.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _require(ok: Tensor, message: str) -> None:
    # Avoid host synchronizations between micro-batches on CUDA.
    if ok.is_cuda:
        torch._assert_async(ok, message)
    elif not bool(ok):
        raise ValueError(message)


def square_threshold(r: Tensor, p: Tensor, delta: float = 0.01) -> tuple[Tensor, Tensor]:
    """Return chart scores and detached per-token implicit derivatives.

    FP64 inputs enable a high-precision reference for finite-difference tests.
    Only the token scores are differentiable. Onset counts are fixed data.
    """
    if not (math.isfinite(delta) and delta > 0) or r.ndim != 2 or r.shape != p.shape:
        raise ValueError("Expected positive delta and matching [batch, tokens] inputs")
    dtype = torch.float64 if r.dtype == torch.float64 else torch.float32
    r = r.to(dtype)
    with torch.no_grad():
        p = p.to(dtype)
        use = p > 0
        mass = p.sum(-1, keepdim=True)
        lo = r.masked_fill(~use, math.inf).amin(-1, keepdim=True) - math.sqrt(delta)
        hi = r.masked_fill(~use, -math.inf).amax(-1, keepdim=True)
        target = delta * mass
        for _ in range(64 if dtype == torch.float64 else 32):
            mid = (lo + hi) * 0.5
            high_loss = (p * (r - mid).relu().square()).sum(-1, keepdim=True) > target
            lo = torch.where(high_loss, mid, lo)
            hi = torch.where(high_loss, hi, mid)
        root = (lo + hi) * 0.5
        a = p * (r - root).relu()
        denom = a.sum(-1, keepdim=True)
        _require((p >= 0).all() & (mass > 0).all() & torch.isfinite(mass).all()
                 & torch.isfinite(r).all() & torch.isfinite(root).all()
                 & (denom > 0).all() & torch.isfinite(denom).all(),
                 "Invalid onset counts, nonfinite scores, or degenerate threshold root")
        w = a / denom
    score = root.squeeze(-1)
    if torch.is_grad_enabled() and r.requires_grad:
        score = score + (w * (r - r.detach())).sum(-1)
    return score, w


class LocalBlock(nn.Module):
    def __init__(self, dilation: int):
        super().__init__()
        self.norm = nn.LayerNorm(96)
        self.temporal = nn.Conv1d(96, 96, 3, dilation=dilation, padding=dilation)
        # A per-time linear map is a kernel-size-one convolution.
        self.point = nn.Linear(96, 96)

    def forward(self, h: Tensor, valid: Tensor) -> Tensor:
        # Mask after LN too, as its learned offset need not be zero.
        y = self.norm(h).to(h.dtype) * valid
        y = self.temporal(y.transpose(1, 2)).transpose(1, 2)
        return (h + self.point(F.gelu(y))) * valid


class LocalCNN(nn.Module):
    """A 517-frame receptive field on the raster, centered on frame 2*i."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(20, 64, 5, padding=2)
        self.conv2 = nn.Conv1d(64, 64, 5, padding=2)
        self.conv3 = nn.Conv1d(64, 96, 5, padding=2, stride=2)
        self.norm = nn.LayerNorm(96)
        self.blocks = nn.ModuleList(LocalBlock(d) for d in (1, 2, 4, 8, 16, 32) * 2)
        self.head = nn.Linear(96, 1)

    def forward(self, x: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        valid = torch.arange(x.shape[-1], device=x.device)[None, None, :] < lengths[:, None, None]
        h = F.gelu(self.conv1(x * valid)) * valid
        h = F.gelu(self.conv2(h)) * valid
        h = F.gelu(self.conv3(h)).transpose(1, 2).contiguous()
        valid = valid[:, :, ::2].transpose(1, 2)
        h = self.norm(h).to(h.dtype) * valid
        for block in self.blocks:
            h = block(h, valid)
        d = self.head(h).squeeze(-1) * valid.squeeze(-1)
        return h, d.float() if d.dtype in (torch.float16, torch.bfloat16) else d


class HistoryCNN(nn.Module):
    """Lane-major (press, hold, release) triples -> four groups of 16 features."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(12, 64, 8, stride=4, groups=4, bias=False)
        self.conv2 = nn.Conv1d(64, 64, 10, stride=5, groups=4, bias=False)

    def forward(self, hist: Tensor, lengths: Tensor) -> Tensor:
        batch, _, frames = hist.shape
        buckets = frames // 20
        # A write from an incomplete bucket never becomes visible to scoring.
        full = (torch.arange(buckets, device=hist.device) + 1) * 20 <= lengths[:, None]
        active = hist.reshape(batch, 4, 3, buckets, 20).ne(0).any(dim=(2, 4))
        active = active.transpose(1, 2) & full[:, :, None]
        z = F.gelu(self.conv1(F.pad(hist, (4, 0))))
        z = F.gelu(self.conv2(F.pad(z, (5, 0)))).transpose(1, 2)
        return (z.reshape(batch, buckets, 4, 16) * active.unsqueeze(-1)).flatten(2)


def exponential_states(u: Tensor, log_decay: Tensor) -> Tensor:
    """Inclusive EMA with O(log M) parallel scan rounds and bounded factors."""
    # After each round the partial sum covers twice as many input steps.
    # This avoids the growing inverse powers of a rescaled cumulative sum.
    h = -log_decay.expm1() * u
    step = 1
    while step < u.size(1):
        rho = (log_decay * step).exp()
        tail = torch.addcmul(h[:, step:], h[:, :-step], rho)
        h = torch.cat((h[:, :step], tail), dim=1)
        step *= 2
    return h


class ScalarAttention(nn.Module):
    """Four 16-dimensional Q/K heads with one scalar V per lane.

    Internally row i scores bucket i+1, so the diagonal is allowed. Each block
    visits the whole prefix, including genuine silent buckets with zero values.
    """

    def __init__(self, arm: str, query_chunk: int):
        super().__init__()
        self.arm = arm
        self.query_chunk = query_chunk
        self.q = nn.Linear(64, 64, bias=False)
        self.k = nn.Linear(64, 64, bias=False)
        bins = torch.arange(32, dtype=torch.float32)
        self.time_bias = nn.Parameter((-torch.log1p(0.2 * 2 ** (bins / 2))).repeat(4, 1))

    def _block(self, q: Tensor, k: Tensor, v: Tensor, by_lag: Tensor, start: int) -> Tensor:
        # Autocast is disabled in the caller for all memory accumulation.
        pos = torch.arange(k.size(2), device=k.device)
        lag = pos[start:, None] - pos[None, :]  # actual lag minus one
        logits = (q @ k.transpose(-1, -2)) * 0.25
        logits = logits + by_lag[:, lag.clamp_min(0)]
        logits = logits.masked_fill(lag < 0, -math.inf)
        if self.arm == "D":
            weights = logits.softmax(dim=-1)
        else:
            weights = logits.sigmoid() * 0.2
        return weights @ v

    def forward(self, u: Tensor, values: Tensor) -> Tensor:
        batch, steps, _ = u.shape
        q = self.q(u).view(batch, steps, 4, 16).transpose(1, 2)
        k = self.k(u).view(batch, steps, 4, 16).transpose(1, 2)
        v = values.transpose(1, 2).unsqueeze(-1)
        lags = torch.arange(1, steps + 1, device=u.device, dtype=torch.float32)
        bins = (2 * lags.log2()).long().clamp_max(31)
        by_lag = self.time_bias[:, bins]
        pieces = []
        for start in range(0, steps, self.query_chunk):
            end = min(start + self.query_chunk, steps)
            args = (q[:, :, start:end], k[:, :, :end], v[:, :, :end], by_lag, start)
            if torch.is_grad_enabled() and steps > self.query_chunk:
                out = checkpoint(self._block, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                out = self._block(*args)
            pieces.append(out)
        return torch.cat(pieces, dim=2).squeeze(-1).transpose(1, 2)


class History(nn.Module):
    def __init__(self, arm: str, query_chunk: int):
        super().__init__()
        self.arm = arm
        self.encoder = HistoryCNN()
        self.value = nn.Parameter(torch.empty(4, 16))
        nn.init.uniform_(self.value, -0.25, 0.25)
        self.gate = nn.Linear(96, 4, bias=False)
        nn.init.zeros_(self.gate.weight)
        if arm == "B":
            tau = torch.tensor([2., 5., 15., 60.]).repeat_interleave(4).repeat(4)
            self.register_buffer("log_decay", -0.2 / tau, persistent=False)
        elif arm == "C":
            self.gru = nn.GRU(64, 64, batch_first=True, bias=False)
        else:
            self.attention = ScalarAttention(arm, query_chunk)

    def project(self, x: Tensor) -> Tensor:
        return (x.unflatten(-1, (4, 16)) * self.value).sum(-1)

    def memory(self, hist: Tensor, lengths: Tensor) -> Tensor:
        u = self.encoder(hist, lengths)
        # No valid query can see padding. Dropping padded *queries* below
        # avoids all-masked softmax rows for very short charts in a batch.
        buckets = u.size(1)
        with torch.autocast(device_type=hist.device.type, enabled=False):
            u = u[:, :-1].to(self.value.dtype)
            if buckets == 1:
                return u.new_zeros((u.size(0), 1, 4))
            if self.arm == "B":
                m = self.project(exponential_states(u, self.log_decay))
            elif self.arm == "C":
                m = self.project(self.gru(u)[0])
            else:
                m = self.attention(u, self.project(u))
            valid = torch.arange(1, buckets, device=hist.device) * 20 < lengths[:, None]
            return F.pad(m * valid[:, :, None], (0, 0, 1, 0))

    def forward(self, h: Tensor, hist: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        m = self.memory(hist, lengths)
        gate = self.gate(h).to(m.dtype).unflatten(1, (m.size(1), 10))
        s = (gate * m.unsqueeze(2)).sum(-1).tanh().flatten(1)
        return s, m


class CNNHistory(nn.Module):
    """A local-only model (A) or the same model with memory (B through E)."""

    def __init__(self, arm: str, seed: int = 0, query_chunk: int = 256):
        super().__init__()
        if arm not in ("A", "B", "C", "D", "E") or query_chunk < 1:
            raise ValueError("Expected arm A-E and positive query_chunk")
        self.arm = arm
        # Construct on CPU with private seeds, independent of sampling and
        # without changing the caller's CPU or CUDA generator state.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.local = LocalCNN()
            torch.default_generator.manual_seed(seed + 1)
            self.history = None if arm == "A" else History(arm, query_chunk)

    def forward(
        self,
        x: Tensor | None,
        hist: Tensor | None,
        p: Tensor,
        lengths: Tensor,
        *,
        local_features: tuple[Tensor, Tensor] | None = None,
        return_details: bool = False,
    ):
        batch, tokens = p.shape
        if tokens == 0 or tokens % 10 or lengths.shape != (batch,):
            raise ValueError("Pad full charts to a multiple of 20 raw frames")
        if local_features is None:
            if x is None or x.shape != (batch, 20, tokens * 2):
                raise ValueError("Expected x [batch, 20, 2*tokens]")
            h, d = self.local(x, lengths)
        else:
            h, d = local_features
            if h.shape != (batch, tokens, 96) or d.shape != p.shape:
                raise ValueError("Mismatched cached local features")
        if self.history is None:
            s = torch.zeros_like(d)
            m = d.new_zeros((batch, tokens // 10, 4))
        else:
            if hist is None or hist.shape != (batch, 12, tokens * 2):
                raise ValueError("Expected hist [batch, 12, 2*tokens]")
            s, m = self.history(h, hist, lengths)
        # Ignore padding even when the caller supplied precomputed features.
        valid = torch.arange(tokens, device=p.device) * 2 < lengths[:, None]
        _require(((lengths > 0) & (lengths <= 2 * tokens)).all()
                 & ((p == 0) | valid).all(), "Invalid length or onset in padding")
        s = s * valid
        r = d + s
        score, w = square_threshold(r, p)
        if return_details:
            return score, dict(h=h, d=d, s=s, r=r, w=w, m=m)
        return score
