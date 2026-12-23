"""C2 event CNNs. Real millisecond lags define the convolution and attention.

The first layer uses a continuous, piecewise-linear five-tap kernel. Subsequent
layers use learned signed time bins, evaluated by differences of prefix sums.
No interpolation onto a global time grid or event-index dilation is used.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

from dcr.cnn_history import square_threshold
from dcr.cnn_rf import SCALE
from dcr.cnn_rf_attention import _rotate
from dcr.cnn_sv35_c2 import C2NoSV
from dcr.cnn_sv35_raster import RasterCache

# Reallocate 170 ms from the first seven temporal blocks to the stem.
# Per-side stem support is 150 + 40 + 40 ms, formerly 60 ms.
FIRST_RADII = (17, 35, 69, 139, 278, 555, 17)
HALO_MS = 27420
TAPS_MS = (-100, -50, 0, 50, 100)


def event_features(events):
    """Return sorted distinct event times, chord-weighted mass and 4x3 features."""
    t, lane, end = events.T
    hold = end >= 0
    times, idx = np.unique(np.r_[t, end[hold]], return_inverse=True)
    idx = idx.reshape(-1)
    starts, tails = idx[:len(t)], idx[len(t):]
    x = np.zeros((len(times), 12), np.int32)
    np.add.at(x, (starts, lane), 1)
    np.add.at(x, (tails, 8 + lane[hold]), 1)
    np.add.at(x, (starts[hold], 4 + lane[hold]), 1)
    np.add.at(x, (tails, 4 + lane[hold]), -1)
    x[:, 4:8] = np.clip(np.cumsum(x[:, 4:8], axis=0), 0, 1)
    return times, x[:, :4].sum(axis=1), x


def encode(events):
    """Compute sum_j max(0,1-|t_j-t_i-k|/50) x_j for each tap k.

    The two prefix arrays keep the triangular basis exact in integer arithmetic.
    Each output row corresponds to a time, including release-only time points.
    """
    t, mass, x = event_features(events)
    t = t.astype(np.int64)
    t -= t[0]
    centers = t[:, None] + np.array(TAPS_MS)
    edges = np.searchsorted(t, t[:, None] + np.arange(-150, 151, 50))
    left, mid, right = edges[:, :-2], edges[:, 1:-1], edges[:, 2:]
    count = np.pad(x.cumsum(0, dtype=np.int64), ((1, 0), (0, 0)))
    moment = np.pad((x * t[:, None]).cumsum(0), ((1, 0), (0, 0)))
    a = (50 - centers)[..., None] * (count[mid] - count[left]) + moment[mid] - moment[left]
    b = (50 + centers)[..., None] * (count[right] - count[mid]) - moment[right] + moment[mid]
    packed = np.empty((len(t), 61), np.float32)
    packed[:, 0] = t
    packed[:, 1:] = (a + b).reshape(len(t), -1) / 50
    if mass.sum() != len(events) or t[-1] >= 2**24 or np.any(packed < 0):
        raise ValueError("Invalid event convolution input")
    return packed, mass.astype(np.float32)


class EventCache(RasterCache):
    """Keep original frame counts for batch grouping, return event lengths for masks."""

    def __init__(self, archive):
        super().__init__(archive=archive)
        self.memo = {}

    def batch(self, ids):
        for i in ids:
            if i not in self.memo:
                self.memo[i] = encode(self.events(i))
        lengths = np.array([len(self.memo[i][0]) for i in ids], dtype=np.int64)
        width = (int(lengths.max()) + 7) // 8 * 8
        x = np.zeros((len(ids), width, 61), np.float32)
        p = np.zeros((len(ids), width), np.float32)
        for j, i in enumerate(ids):
            n = lengths[j]
            x[j, :n], p[j, :n] = self.memo[i]
        return torch.from_numpy(x), None, torch.from_numpy(p), torch.from_numpy(lengths)


def taps(layer, parts):
    """Combine the time-bin summaries with the original 1D kernel matrices."""
    w = layer.weight.transpose(1, 2).flatten(1)
    return F.linear(torch.cat(parts, dim=-1), w, layer.bias)


def boundaries(times, valid, radii):
    """Half-open prefix endpoints for both sides, inclusive of the outer radius."""
    b, n = times.shape
    times = times.masked_fill(~valid, 2**29).contiguous()
    rad = times.new_tensor(sorted(set(radii)))
    edges = torch.cat([-rad, rad + 1])
    look = times[:, :, None] + edges
    loc = torch.searchsorted(times, look.reshape(b, -1)).view_as(look)
    batches = torch.arange(b, device=times.device)[:, None] * (n + 1)
    center = (torch.arange(n, device=times.device) + batches).reshape(-1)
    lo, hi = (loc.long() + batches[..., None]).chunk(2, dim=2)
    return center, {r: (lo[:, :, j].reshape(-1), hi[:, :, j].reshape(-1))
                    for j, r in enumerate(sorted(set(radii)))}


def time_conv(layer, h, center, bounds, radius, five=False):
    """A signed box kernel over actual elapsed time. Never cross a chart boundary."""
    b, n, d = h.shape
    # Use FP32 cumulative sums even under bf16 autocast.
    dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    prefix = F.pad(h.cumsum(dim=1, dtype=dtype), (0, 0, 1, 0)).flatten(0, 1)

    def at(index):
        return prefix.index_select(0, index).view(b, n, d)

    left, right = bounds[radius]
    if five:
        inner_l, inner_r = bounds[radius // 2]
        a, z = at(inner_l), at(inner_r)
        parts = [a - at(left), at(center) - a, h, z - at(center + 1), at(right) - z]
    else:
        # Fixed scale controls variance in wide bins without erasing note density.
        scale = 1 / math.sqrt(max(1., radius / 80))
        parts = [(at(center) - at(left)) * scale, h, (at(right) - at(center + 1)) * scale]
    return taps(layer, [v.to(h.dtype) for v in parts])


def attend(layer, h, times, valid):
    """True-time RoPE and an exact ±27.42 s mask. Key slicing bounds long charts."""
    b, n, _ = h.shape
    q, k, v = layer.qkv(layer.norm1(h)).view(b, n, 3, 4, 24).unbind(2)
    theta = times.float()[:, :, None, None] * (layer.freq / 20.)
    cos, sin = theta.cos(), theta.sin()
    q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    # Derive a safe halo from the actual chart. Round up for the CUDA SDPA backend.
    sorted_t = times.masked_fill(~valid, 2**29).contiguous()
    stop = torch.searchsorted(sorted_t, sorted_t + HALO_MS, right=True)
    spans = (stop - torch.arange(n, device=h.device)).masked_fill(~valid, 0)
    halo = ((int(spans.max()) + 7) // 8) * 8
    pieces = []
    for start in range(0, n, 512):
        end = min(n, start + 512)
        a, z = max(0, start - halo), min(n, end + halo)
        lag = times[:, start:end, None] - times[:, None, a:z]
        allowed = (lag.abs() <= HALO_MS) & valid[:, None, a:z]
        # Give padded queries a finite softmax, then zero their outputs.
        allowed[:, :, 0] |= ~valid[:, start:end]
        y = F.scaled_dot_product_attention(
            q[:, start:end].transpose(1, 2), k[:, a:z].transpose(1, 2),
            v[:, a:z].transpose(1, 2), attn_mask=allowed[:, None])
        pieces.append(y.transpose(1, 2))
    u = (h + layer.out(torch.cat(pieces, 1).flatten(2))) * valid[..., None]
    return (u + layer.ffn(u)) * valid[..., None]


class RelativeNoSV(C2NoSV):
    """Change only the time representation and operators of the tied model."""

    def __init__(self, arm, seed, stats):
        super().__init__(arm, seed, stats)
        self.radii = FIRST_RADII + tuple(20 * d for d in self.dilations[7:])
        if sum(self.radii) + 230 != 60 + 20 * sum(self.dilations):
            raise ValueError("Unexpected receptive field")

    def forward(self, x, od, p, lengths, *, return_details=False, local_features=None):
        if local_features is not None or x.ndim != 3 or x.shape[2] != 61:
            raise ValueError("Expected packed millisecond event features")
        b, n = p.shape
        if x.shape[:2] != (b, n) or lengths.shape != (b,) or od.shape != (b,):
            raise ValueError("Mismatched event shapes")
        valid = torch.arange(n, device=x.device)[None, :] < lengths[:, None]
        mask = valid[..., None]
        times = x[:, :, 0].to(torch.int32).contiguous()
        center, bounds = boundaries(times, valid, (20, 40, *self.radii))
        features = F.pad(x[:, :, 1:].reshape(b, n, 5, 12), (0, 3)).flatten(2)
        local = self.local
        h = F.gelu(F.linear(features, local.conv1.weight.transpose(1, 2).flatten(1),
                            local.conv1.bias)) * mask
        h = F.gelu(time_conv(local.conv2, h, center, bounds, 40, True)) * mask
        h = F.gelu(time_conv(local.conv3, h, center, bounds, 40, True)) * mask
        h = local.norm(h).to(h.dtype) * mask
        for i, (block, radius) in enumerate(zip(local.blocks, self.radii)):
            if i == 6 and self.attention is not None:
                h = attend(self.attention, h, times, valid)
            y = time_conv(block.temporal, block.norm(h).to(h.dtype) * mask, center, bounds, radius)
            h = (h + block.point(F.gelu(y))) * mask
        r = local.head(h).squeeze(-1) * valid
        if r.dtype in (torch.float16, torch.bfloat16):
            r = r.float()
        score, w = square_threshold(r, p, delta=SCALE**2)
        shift = self.od_slope * od.to(score)
        score = score + shift
        return (score, dict(r=r, w=w, shift=shift)) if return_details else score
