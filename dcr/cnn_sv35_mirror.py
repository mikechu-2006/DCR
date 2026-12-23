"""Left/right invariant SV35 models with a single shared S or H60 backbone."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from dcr.cnn_history import square_threshold
from dcr.cnn_rf import SCALE
from scripts.cnn_sv35_train import NoSV


def mirror_lanes(x: torch.Tensor) -> torch.Tensor:
    """Reflect all four lanes together in the 100 Hz input, preserving time."""
    if x.ndim != 3 or x.size(1) not in (12, 20):
        raise ValueError("Expected [batch, 12 or 20, frames] chart input")
    # Three contiguous groups of four lanes: onsets, holds and releases.
    notes = x[:, :12].unflatten(1, (3, 4)).flip(2).flatten(1, 2)
    return notes if x.size(1) == 12 else torch.cat((notes, x[:, 12:]), dim=1)


class MirrorNoSV(NoSV):
    """Average the two local difficulty sequences, then solve one chart root.

    Train and evaluation use the same symmetry. Parameters and checkpoint keys
    match NoSV. Each chart occupies two rows in the activation batch.
    """

    def __init__(self, arm, seed, stats):
        if arm not in ("S", "H60"):
            raise ValueError("Expected S or H60 without a raw bypass")
        super().__init__(arm, seed, stats)

    def _scores(self, cnn, lengths):
        # Run only the pre-pooling part of ReceptiveCNN. Calling its full
        # forward would solve an additional pair of unused threshold roots.
        local = self.local
        if self.attention is None:
            return local(cnn, lengths)[1]
        valid = torch.arange(cnn.size(2), device=cnn.device)[None, None, :] < lengths[:, None, None]
        h = F.gelu(local.conv1(cnn * valid)) * valid
        h = F.gelu(local.conv2(h)) * valid
        h = F.gelu(local.conv3(h)).transpose(1, 2).contiguous()
        valid = valid[:, :, ::2].transpose(1, 2)
        h = local.norm(h).to(h.dtype) * valid
        for i, block in enumerate(local.blocks):
            if i == 6:
                h = self.attention(h, None, lengths)  # H60 only reads h.
            h = block(h, valid)
        r = local.head(h).squeeze(-1) * valid.squeeze(-1)
        return r.float() if r.dtype in (torch.bfloat16, torch.float16) else r

    def forward(self, x, od, p, lengths, *, return_details=False, local_features=None):
        if local_features is not None or x.ndim != 3 or x.size(1) not in (12, 20):
            raise ValueError("Expected raw SV35 input without cached local features")
        batch, _, frames = x.shape
        if (od.shape != (batch,) or lengths.shape != (batch,) or frames % 2
                or p.shape != (batch, frames // 2)):
            raise ValueError("Mismatched chart geometry or OD")
        # Restrict both views to note channels. The two SV inputs and the
        # constant OD input in the archived 15-channel stem stay zero.
        notes = x[:, :12]
        cnn = F.pad(torch.cat((notes, mirror_lanes(notes)), dim=0), (0, 0, 0, 3))
        left, right = self._scores(cnn, lengths.repeat(2)).chunk(2, dim=0)
        r = (left + right) * 0.5
        score, w = square_threshold(r, p, delta=SCALE**2)
        shift = self.od_slope * od.to(score)
        score = score + shift
        return (score, dict(r=r, w=w, shift=shift)) if return_details else score
