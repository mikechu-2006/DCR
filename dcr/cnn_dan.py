"""Local P4 CNN with fixed square 0.4 readout and OD and tempo ablations."""
from __future__ import annotations

import torch
from torch import nn

from dcr.cnn_history import CNNHistory, square_threshold

# TARGET selects validation comparisons only. Both training and scoring use fixed a=0.4.
TARGET = .965
SCALES = {2: .4}
DROPS = {
    "base": (), "od_head": (), "od_input": (), "od_both": (),
    "no_bpm": (12,), "no_beat": (13, 14), "no_bar": (15, 16),
    "no_phase": (13, 14, 15, 16), "no_tempo": (12, 13, 14, 15, 16),
}
ARMS = tuple(DROPS)


class DanCNN(CNNHistory):
    """19 raster channels plus an optional standardized chart-wide OD plane."""

    def __init__(self, power: int, arm: str, seed: int = 0):
        if power not in SCALES or arm not in DROPS:
            raise ValueError((power, arm))
        super().__init__("A", seed)
        self.power, self.scale, self.arm = power, SCALES[power], arm
        self.early = arm in ("od_input", "od_both")
        self.late = arm in ("od_head", "od_both")
        # Preserve the CNN19 initialization and repurpose the old Kiai slot for OD.
        with torch.no_grad():
            self.local.conv1.weight[:, 19].zero_()
        self.od_slope = nn.Parameter(torch.zeros(()))
        keep = torch.ones(1, 19, 1)
        keep[:, list(DROPS[arm])] = 0
        self.register_buffer("keep", keep, persistent=False)

    def forward(self, x, od, p, lengths, *, local_features=None, return_details=False):
        if local_features is not None or x.ndim != 3 or x.size(1) != 19:
            raise ValueError("Expected uncached note, tempo and SV inputs without Kiai")
        batch, _, frames = x.shape
        if (od.shape != (batch,) or lengths.shape != (batch,) or frames % 2
                or p.shape != (batch, frames // 2)):
            raise ValueError("Expected one OD and length per chart and matching 50 Hz counts")
        od = od.to(device=x.device, dtype=torch.float32)
        channel = od if self.early else torch.zeros_like(od)
        # LocalCNN masks all channels, including broadcast OD, before the first convolution.
        inputs = torch.cat((x * self.keep, channel[:, None, None].expand(-1, 1, frames)), dim=1)
        _, r = self.local(inputs, lengths)
        shift = self.od_slope * od if self.late else torch.zeros_like(od)
        score = square_threshold(r, p, delta=.16)[0] + shift
        if return_details:
            return score, dict(r=r, shift=shift)
        return score
