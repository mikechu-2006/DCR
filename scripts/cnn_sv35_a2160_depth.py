"""Architecture-only prototype. Preserve the attention window and H60 token grid."""
import torch
from torch import nn

from dcr.cnn_history import LocalBlock
from scripts import cnn_sv35_backbone_train as bb


class BlockGroup(nn.ModuleList):
    """Keep the two stacks separated by the existing attention insertion point."""
    def forward(self, h, valid):
        for layer in self:
            h = layer(h, valid)
        return h


def build(arm, seed, stats, *, extra=1, parallel=True):
    """Append extra independent residual blocks to each half of A2-160."""
    if extra not in (0, 1, 2):
        raise ValueError(extra)
    net = bb.model(arm, seed, stats, arch="A2-160")
    if not extra:
        return net
    with torch.random.fork_rng(devices=[]):
        for end in (5,11):
            group = BlockGroup([net.local.blocks[end]])
            for j in range(extra):
                torch.default_generator.manual_seed(20261220 + 100*seed + 4*end + j)
                block = LocalBlock(32)
                if parallel:
                    block.temporal = bb.Parallel(block.temporal, 8)
                group.append(block)
            net.local.blocks[end] = group
    net.dilations = (net.dilations[:6] + (32,)*extra)*2
    return net
