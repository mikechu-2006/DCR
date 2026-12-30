"""Duplicate the eight-block front sequence after attention for S8/C640 variants."""
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history import LocalBlock, square_threshold
from dcr.cnn_rf import SCALE
from scripts import cnn_sv35_front as front
from scripts import cnn_sv35_front_candidates as candidates

STRUCTURES = ('S8-2', 'C640-2', 'S8-post', 'C640-post', 'S8-2-post', 'C640-2-post')
# Post variants repeat the front dilations after attention, with the same near branches.
PLANS = {
    'S8-2': ('S8-2', ()),
    'C640-2': ('C640-2', ()),
    'S8-post': ('S8', None),
    'C640-post': ('C640', None),
    'S8-2-post': ('S8-2', None),
    'C640-2-post': ('C640-2', None),
}


class PostFront(front.Front):
    """Eight front blocks, attention, then a second copy of the same eight blocks."""
    def __init__(self, arm, seed, stats, *, pre_name):
        far, near = candidates.PLANS[pre_name]
        base = 'P0' if len(far) == 6 else 'S8'
        super().__init__(arm, seed, stats, name=base)
        self.dilations = far
        for i, (block, rate) in enumerate(zip(self.local.blocks, far, strict=True)):
            block.temporal.padding = block.temporal.dilation = (rate,)
            if near and i >= len(far) - 2:
                block.temporal = candidates.MultiRate(block.temporal, (rate, *near))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed + 2)
            post_blocks = []
            while len(post_blocks) < len(far):
                post_blocks.append(LocalBlock(1))
        for i, (block, rate) in enumerate(zip(post_blocks, far, strict=True)):
            block.temporal.padding = block.temporal.dilation = (rate,)
            if near and i >= len(far) - 2:
                block.temporal = candidates.MultiRate(block.temporal, (rate, *near))
        self.pre_blocks = len(far)
        self.local.blocks = torch.nn.ModuleList(list(self.local.blocks) + post_blocks)
        self.dilations = tuple(far) + tuple(far)

    def forward(self, x, od, p, lengths, *, return_details=False, local_features=None):
        if local_features is not None or x.ndim != 3 or x.size(1) != 20:
            raise ValueError('Expected 20-channel chart inputs')
        batch, _, frames = x.shape
        if (od.shape != (batch,) or lengths.shape != (batch,) or frames % 2
                or p.shape != (batch, frames // 2)):
            raise ValueError('Invalid chart shapes')
        cnn = torch.cat((x[:, :12], x.new_zeros(batch, 3, frames)), dim=1)
        local = self.local
        valid = torch.arange(frames, device=x.device)[None, None, :] < lengths[:, None, None]
        h = F.gelu(local.conv1(cnn * valid)) * valid
        h = F.gelu(local.conv2(h)) * valid
        h = F.gelu(local.conv3(h)).transpose(1, 2).contiguous()
        valid = valid[:, :, ::2].transpose(1, 2)
        h = local.norm(h).to(h.dtype) * valid
        for block in local.blocks[:self.pre_blocks]:
            h = block(h, valid)
        if self.attention is not None:
            assert not self.attention.use_raw
            h = self.attention(h, x, lengths)
        for block in local.blocks[self.pre_blocks:]:
            h = block(h, valid)
        r = local.head(h).squeeze(-1) * valid.squeeze(-1)
        if r.dtype in (torch.bfloat16, torch.float16):
            r = r.float()
        score, weight = square_threshold(r, p, delta=SCALE**2)
        shift = self.od_slope * od.to(score)
        score = score + shift
        return (score, dict(r=r, w=weight, shift=shift)) if return_details else score


def build(name, arm, seed, stats):
    pre_name, duplicated = PLANS[name]
    if duplicated is None:
        return PostFront(arm, seed, stats, pre_name=pre_name)
    return candidates.build(arm, seed, stats, name=pre_name)
