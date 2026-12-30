"""P0 with local-feature skip heads into the per-position difficulty score.

The base P0 readout and square-threshold aggregation stay unchanged.  At the
joint stage (when attention exists), zero-initialised linear heads add scalar
per-position residuals from selected pre-attention CNN blocks.  A plain P0
replicate has no skip heads.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front as front  # noqa: E402
from scripts import cnn_sv35_front_candidates as candidates  # noqa: E402
from dcr.cnn_history import square_threshold  # noqa: E402
from dcr.cnn_rf import SCALE  # noqa: E402

SKIP_STRUCTURES = ("P0-SKIP6", "P0-SKIP456")
SKIP_DEPTHS = {"P0-SKIP6": (6,), "P0-SKIP456": (4, 5, 6)}
SKIP_SEED_OFFSET = 5
BASE = "P0"


class SkipReadout(nn.Module):
    """Per-depth LayerNorm + linear scalar heads, all starting at zero."""

    def __init__(self, depths, dim: int = 96):
        super().__init__()
        self.depths = tuple(depths)
        self.heads = nn.ModuleList()
        for _ in self.depths:
            head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
            with torch.no_grad():
                head[-1].weight.zero_()
                head[-1].bias.zero_()
            self.heads.append(head)

    def forward(self, features, valid: torch.Tensor) -> torch.Tensor:
        if len(features) != len(self.heads):
            raise ValueError("Expected one feature per configured depth")
        out = None
        for head, feature in zip(self.heads, features, strict=True):
            term = head(feature).squeeze(-1)
            out = term if out is None else out + term
        return out * valid[..., 0].to(out.dtype)


class SkipFront(front.Front):
    """P0 backbone with additive local-feature skip heads at the readout."""

    def __init__(self, arm, seed, stats, *, name):
        if name not in SKIP_DEPTHS:
            raise ValueError(f"Unknown skip structure {name!r}")
        far, near = candidates.PLANS[BASE]
        super().__init__(arm, seed, stats, name='P0')
        if tuple(self.dilations) != tuple(far) or near:
            raise ValueError('Skip experiments require the plain P0 front')
        self.skip_depths = SKIP_DEPTHS[name]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + SKIP_SEED_OFFSET)
            self.skip_readout = SkipReadout(self.skip_depths)

    def forward(self, x, od, p, lengths, *, return_details=False, local_features=None):
        if local_features is not None or x.ndim != 3 or x.size(1) != 20:
            raise ValueError('Expected 20-channel chart inputs')
        batch, _, frames = x.shape
        if (od.shape != (batch,) or lengths.shape != (batch,) or frames % 2
                or p.shape != (batch, frames // 2)):
            raise ValueError('Invalid chart shapes')
        # Match P0. The last three local channels (two SV, one OD) stay zero.
        cnn = torch.cat((x[:, :12], x.new_zeros(batch, 3, frames)), dim=1)
        local = self.local
        valid = torch.arange(frames, device=x.device)[None, None, :] < lengths[:, None, None]
        h = F.gelu(local.conv1(cnn * valid)) * valid
        h = F.gelu(local.conv2(h)) * valid
        h = F.gelu(local.conv3(h)).transpose(1, 2).contiguous()
        valid = valid[:, :, ::2].transpose(1, 2)
        h = local.norm(h).to(h.dtype) * valid
        use_skip = self.attention is not None
        features = {}
        wanted = set(self.skip_depths) if use_skip else set()
        for depth, block in enumerate(local.blocks, 1):
            h = block(h, valid)
            if depth in wanted:
                features[depth] = h
        if self.attention is not None:
            assert not self.attention.use_raw
            h = self.attention(h, x, lengths)
        r = local.head(h).squeeze(-1) * valid.squeeze(-1)
        if r.dtype in (torch.bfloat16, torch.float16):
            r = r.float()
        skip = None
        if self.attention is not None:
            if set(features) != set(self.skip_depths):
                raise ValueError('Missing configured CNN skip features')
            skip = self.skip_readout([features[d] for d in self.skip_depths], valid).float()
            r = r + skip
        score, weight = square_threshold(r, p, delta=SCALE**2)
        shift = self.od_slope * od.to(score)
        score = score + shift
        info = dict(r=r, w=weight, shift=shift)
        if skip is not None:
            info['skip'] = skip
        return (score, info) if return_details else score


def build(arm, seed, stats, name):
    if name not in SKIP_DEPTHS:
        raise ValueError(f'Unknown skip structure {name!r}')
    return SkipFront(arm, seed, stats, name=name)
