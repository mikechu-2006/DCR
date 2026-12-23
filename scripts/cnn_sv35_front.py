"""P0 with a variable number of residual blocks, all before attention."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import LocalBlock, square_threshold
from dcr.cnn_rf import SCALE
from scripts.cnn_sv35_train import NoSV

DILATIONS = {
    'P0': (1, 2, 4, 8, 16, 32),
    'D8': (1,) * 8,
    'S8': (1, 2, 3, 5, 7, 10, 15, 20),
    'D16': (1,) * 16,
    'S16': (1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 9),
}


class Front(NoSV):
    def __init__(self, arm, seed, stats, *, name):
        if arm not in ('S', 'H60'):
            raise ValueError(arm)
        super().__init__(arm, seed, stats)
        self.dilations = DILATIONS[name]
        # Keep the shared prefix, attention and heads identically initialized.
        blocks = self.local.blocks[:len(self.dilations)]
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 2)
            while len(blocks) < len(self.dilations):
                blocks.append(LocalBlock(1))
        for b, d in zip(blocks, self.dilations, strict=True):
            b.temporal.dilation = b.temporal.padding = (d,)
        self.local.blocks = blocks

    def forward(self, x, od, p, lengths, *, return_details=False, local_features=None):
        if local_features is not None or x.ndim != 3 or x.size(1) != 20:
            raise ValueError('Expected 20-channel chart inputs')
        batch, _, frames = x.shape
        if (od.shape != (batch,) or lengths.shape != (batch,) or frames % 2
                or p.shape != (batch, frames // 2)):
            raise ValueError('Invalid chart shapes')
        # Match NoSV. The last three local channels (two SV, one OD) stay zero.
        cnn = torch.cat((x[:, :12], x.new_zeros(batch, 3, frames)), dim=1)
        local = self.local
        valid = torch.arange(frames, device=x.device)[None, None, :] < lengths[:, None, None]
        h = F.gelu(local.conv1(cnn * valid)) * valid
        h = F.gelu(local.conv2(h)) * valid
        h = F.gelu(local.conv3(h)).transpose(1, 2).contiguous()
        valid = valid[:, :, ::2].transpose(1, 2)
        h = local.norm(h).to(h.dtype) * valid
        for block in local.blocks:
            h = block(h, valid)
        if self.attention is not None:
            assert not self.attention.use_raw
            h = self.attention(h, x, lengths)
        r = local.head(h).squeeze(-1) * valid.squeeze(-1)
        if r.dtype in (torch.bfloat16, torch.float16):
            r = r.float()
        score, weight = square_threshold(r, p, delta=SCALE**2)
        shift = self.od_slope * od.to(score)
        score = score + shift
        return (score, dict(r=r, w=weight, shift=shift)) if return_details else score
