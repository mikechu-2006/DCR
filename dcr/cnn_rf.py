"""Fifteen-channel CNN and optional dual-input local Transformer for P4."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from dcr.cnn_history import CNNHistory, square_threshold

TAILS = {"S": (2, 4, 8, 16, 32), "M": (11, 21, 43, 86, 172),
         "L": (46, 92, 185, 370, 740), "XL": (95, 189, 378, 757, 1514)}
RADII = {"H16": 271, "R16": 271, "H60": 1371, "R60": 1371}
ARMS = (*TAILS, *RADII)
NOTE_SV = (*range(12), 17, 18)
SCALE = .4
TARGET = .965


class ReceptiveCNN(CNNHistory):
    """The 20-channel raster remains intact for R. Only the local path sees OD."""

    def __init__(self, arm, seed, stats=None):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("A", seed)
        self.arm = arm
        self.dilations = (1, 2, 4, 8, 16, 32, 1) + TAILS.get(arm, TAILS["S"])
        self.radius = RADII.get(arm, 0)
        self.attention = None
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            # Match the previous no_tempo run on every active weight at step zero.
            conv = self.local.conv1
            self.local.conv1 = nn.Conv1d(15, 64, 5, padding=2)
            self.local.conv1.weight[:, :14].copy_(conv.weight[:, NOTE_SV])
            self.local.conv1.weight[:, 14].zero_()
            self.local.conv1.bias.copy_(conv.bias)
            for block, d in zip(self.local.blocks, self.dilations, strict=True):
                block.temporal.dilation = (d,)
                block.temporal.padding = (d,)
            if arm in RADII:
                from dcr.cnn_rf_attention import RawAttention
                torch.default_generator.manual_seed(seed + 1)
                self.attention = RawAttention(self.radius, arm.startswith("R"), stats["mean"], stats["std"])

    @property
    def field(self):
        return 13 + 4 * (sum(self.dilations) + self.radius)

    def forward(self, x, od, p, lengths, *, local_features=None, return_details=False, raw_override=None):
        if local_features is not None or x.ndim != 3 or x.size(1) != 20:
            raise ValueError("Expected the original 20 channels")
        batch, _, frames = x.shape
        if (od.shape != (batch,) or lengths.shape != (batch,) or frames % 2
                or p.shape != (batch, frames // 2)):
            raise ValueError("Mismatched chart geometry or OD")
        if raw_override is not None and (not self.arm.startswith("R") or raw_override.shape != x.shape):
            raise ValueError("The raw intervention is only defined for R with matching chart geometry")
        z = od.to(device=x.device, dtype=x.dtype)[:, None, None].expand(-1, 1, frames)
        cnn = torch.cat((x[:, :12], x[:, 17:19], z), dim=1)
        if self.attention is None:
            _, r = self.local(cnn, lengths)
        else:
            local = self.local
            valid = torch.arange(frames, device=x.device)[None, None, :] < lengths[:, None, None]
            h = F.gelu(local.conv1(cnn * valid)) * valid
            h = F.gelu(local.conv2(h)) * valid
            h = F.gelu(local.conv3(h)).transpose(1, 2).contiguous()
            valid = valid[:, :, ::2].transpose(1, 2)
            h = local.norm(h).to(h.dtype) * valid
            for i, block in enumerate(local.blocks):
                if i == 6:
                    h = self.attention(h, x if raw_override is None else raw_override, lengths)
                h = block(h, valid)
            r = local.head(h).squeeze(-1) * valid.squeeze(-1)
            if r.dtype in (torch.bfloat16, torch.float16):
                r = r.float()
        score, weight = square_threshold(r, p, delta=SCALE**2)
        return (score, dict(r=r, w=weight)) if return_details else score
