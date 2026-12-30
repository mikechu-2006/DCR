"""Beat Saber H60 with standardized note jump speed at input and readout."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dcr.beatsaber_model import BeatSaberH60
from dcr.cnn_history import _require, square_threshold


class BeatSaberNJS(BeatSaberH60):
    """Keep the pilot initialization and start both NJS paths at zero."""

    def __init__(self):
        super().__init__()
        original = self.conv1
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            conv = nn.Conv1d(129, 96, 5, padding=2)
            conv.weight[:, :128].copy_(original.weight)
            conv.weight[:, 128].zero_()
            conv.bias.copy_(original.bias)
        self.conv1 = conv
        self.njs_slope = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        x: Tensor,
        mass: Tensor,
        lengths: Tensor,
        njs: Tensor,
        use_u: bool = True,
        *,
        return_details: bool = False,
    ):
        """njs is [batch], standardized with frozen training-chart statistics.

        The local scores and pooling weights exclude the direct chart shift.
        With return_details, d - details["shift"] is the square-threshold root.
        """
        if x.ndim != 3 or x.size(1) != 128 or njs.shape != (x.size(0),):
            raise ValueError("Expected [batch, 128, T] and one NJS per chart")
        batch, _, frames = x.shape
        if (
            frames % 2
            or mass.shape != (batch, frames // 2)
            or lengths.shape != (batch,)
            or lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected even T, 50 Hz event mass and 100 Hz lengths")
        njs = njs.to(device=x.device, dtype=torch.float32)
        valid = torch.arange(frames, device=x.device)[None, :] < lengths[:, None]
        _require(
            torch.isfinite(njs).all()
            & ((lengths > 0) & (lengths <= frames) & (lengths % 2 == 0)).all()
            & ((mass == 0) | valid[:, ::2]).all(),
            "Invalid NJS, chart length or event in padding",
        )
        # The frozen pilot forward requires exactly 128 channels. Mask the
        # expanded input in its new storage before any convolution.
        mask = valid[:, None, :]
        channel = njs.to(x.dtype)[:, None, None].expand(-1, 1, frames)
        x = torch.cat((x, channel), dim=1).masked_fill_(~mask, 0)
        h = F.gelu(self.conv1(x)) * mask
        h = F.gelu(self.conv2(h)) * mask
        h = F.gelu(self.conv3(h)).transpose(1, 2).contiguous()
        mask = valid[:, ::2, None]
        h = self.norm(h).to(h.dtype) * mask
        for i, block in enumerate(self.blocks):
            if i == 6:
                h = self.attention(h, x, lengths)
            h = block(h, mask)

        r = self.head(h).squeeze(-1).float() * mask.squeeze(-1)
        root, w = square_threshold(r, mass, delta=0.4**2)
        shift = self.njs_slope * njs
        d = root + shift
        if use_u:
            with torch.autocast(x.device.type, enabled=False):
                p = mass.float()
                p = p / p.sum(1, keepdim=True)
                mean = torch.bmm(p.unsqueeze(1), h.float()).squeeze(1)
                u = 0.7 * self.u_head(F.layer_norm(mean, (96,))).squeeze(1).tanh()
        else:
            u = torch.zeros_like(d)
        if return_details:
            return d, u, {"r": r, "w": w, "shift": shift}
        return d, u
