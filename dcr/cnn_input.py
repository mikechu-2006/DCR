"""Channel and chart-OD controls on the original 5.17 s P4 CNN."""
from __future__ import annotations

import torch
from torch import nn

from dcr.cnn_history import CNNHistory, square_threshold

# A20 indices 0–16 (notes and timing) are shared by all arms.
# Zero the same SV/Kiai channels at training and evaluation.
DROPS = {
    "full": (),
    "no_scroll": (17, 18),
    "no_kiai": (19,),
    "no_scroll_kiai": (17, 18, 19),
    "no_sv": (17,),
    "no_sv_change": (18,),
    "od_head": (), "od_input": (), "od_both": (),
}
ARMS = tuple(DROPS)


class InputCNN(CNNHistory):
    """Share the full 21-input architecture and initialization, including two disabled OD paths."""

    def __init__(self, arm: str, seed: int = 0):
        if arm not in DROPS:
            raise ValueError(arm)
        super().__init__("A", seed)
        self.arm = arm
        self.early = arm in ("od_input", "od_both")
        self.late = arm in ("od_head", "od_both")
        # Preserve all pretrained-free A weights exactly, including first-layer fan-in.
        original = self.local.conv1
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            conv = nn.Conv1d(21, 64, 5, padding=2)
            conv.weight[:, :20].copy_(original.weight)
            conv.weight[:, 20].zero_()
            conv.bias.copy_(original.bias)
        self.local.conv1 = conv
        self.od_slope = nn.Parameter(torch.zeros(()))
        keep = torch.ones(1, 20, 1)
        keep[:, list(DROPS[arm])] = 0
        self.register_buffer("keep", keep, persistent=False)

    def forward(self, x, od, p, lengths, *, local_features=None, return_details=False):
        if local_features is not None or od.shape != (x.size(0),) or x.size(1) != 20:
            raise ValueError("Expected uncached CNN inputs and one standardized OD per chart")
        if x.size(-1) != 2 * p.size(-1) or lengths.shape != od.shape:
            raise ValueError("Expected matching lengths and 50 Hz onset counts")
        od = od.to(device=x.device, dtype=torch.float32)
        valid = torch.arange(x.size(-1), device=x.device)[None, :] < lengths[:, None]
        channel = (od[:, None] * valid) if self.early else torch.zeros_like(valid, dtype=x.dtype)
        # LocalCNN masks the complete input, including the OD channel, before conv1.
        x = torch.cat((x * self.keep, channel[:, None]), dim=1)
        _, r = self.local(x, lengths)
        shift = self.od_slope * od if self.late else torch.zeros_like(od)
        score, w = square_threshold(r, p)
        score = score + shift
        if return_details:
            return score, dict(r=r, w=w, shift=shift)
        return score
