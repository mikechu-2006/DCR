"""Beat Saber Standard H60 with a fixed 0.4 square threshold."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dcr.cnn_history import LocalBlock, _require, square_threshold
from dcr.cnn_rf_attention import RawAttention


class BeatSaberH60(nn.Module):
    """Encode independent full charts. All masks use lengths in 100 Hz frames."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(128, 96, 5, padding=2)
        self.conv2 = nn.Conv1d(96, 96, 5, padding=2)
        self.conv3 = nn.Conv1d(96, 96, 5, padding=2, stride=2)
        self.norm = nn.LayerNorm(96)
        self.blocks = nn.ModuleList(LocalBlock(d) for d in (1, 2, 4, 8, 16, 32) * 2)
        # RawAttention only needs the 20-channel statistics for its disabled bypass.
        self.attention = RawAttention(1371, False, torch.zeros(20), torch.ones(20))
        self.head = nn.Linear(96, 1)
        self.u_head = nn.Linear(96, 1)
        nn.init.zeros_(self.u_head.weight)
        nn.init.zeros_(self.u_head.bias)

    def forward(
        self,
        x: Tensor,
        mass: Tensor,
        lengths: Tensor,
        use_u: bool = True,
        *,
        return_details: bool = False,
    ):
        """Return (difficulty, log scale) and optionally a dict with 50 Hz r and w.

        x is [batch, 128, T] at 100 Hz. mass is [batch, T/2] with one
        count per ordinary block or chain head, summed at coincident times.
        Set use_u=False to skip the scale head during the first training stage.
        """
        if x.ndim != 3 or x.size(1) != 128:
            raise ValueError("Expected [batch, 128, T] input")
        batch, _, frames = x.shape
        if (
            frames % 2
            or mass.shape != (batch, frames // 2)
            or lengths.shape != (batch,)
            or lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected even T, 50 Hz event mass and 100 Hz lengths")
        valid = torch.arange(frames, device=x.device)[None, :] < lengths[:, None]
        _require(
            ((lengths > 0) & (lengths <= frames) & (lengths % 2 == 0)).all()
            & ((mass == 0) | valid[:, ::2]).all(),
            "Invalid chart length or event in padding",
        )
        mask = valid[:, None, :]
        h = F.gelu(self.conv1(x.masked_fill(~mask, 0))) * mask
        h = F.gelu(self.conv2(h)) * mask
        h = F.gelu(self.conv3(h)).transpose(1, 2).contiguous()
        mask = valid[:, ::2, None]
        h = self.norm(h).to(h.dtype) * mask
        for i, block in enumerate(self.blocks):
            if i == 6:
                h = self.attention(h, x, lengths)
            h = block(h, mask)

        r = self.head(h).squeeze(-1).float() * mask.squeeze(-1)
        d, w = square_threshold(r, mass, delta=0.4**2)
        if use_u:
            # Match the original H60 readout in FP32 even under BF16 autocast.
            with torch.autocast(x.device.type, enabled=False):
                p = mass.float()
                p = p / p.sum(1, keepdim=True)
                mean = torch.bmm(p.unsqueeze(1), h.float()).squeeze(1)
                u = 0.7 * self.u_head(F.layer_norm(mean, (96,))).squeeze(1).tanh()
        else:
            u = torch.zeros_like(d)
        if return_details:
            return d, u, {"r": r, "w": w}
        return d, u
