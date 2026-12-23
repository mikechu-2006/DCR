"""Single-seed architecture ablations on the unfiltered A995/SV35 Old90 schedule."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_train as old

exp = old.exp
NoSV = exp.base.NoSV
ROOT = old.p4.RUN_DIR / "backbone"
ARCHS = ("A1", "A2-80", "A2-160", "B", "C")
SEED = 1


class Parallel(nn.Conv1d):
    """Reuse the exact baseline tensor initialization, splitting only output filters."""

    def __init__(self, original, near):
        far, = original.dilation
        super().__init__(96, 96, 3, dilation=far, padding=far)
        self.load_state_dict(original.state_dict())
        self.near = near

    def forward(self, x):
        w, b = self.weight.chunk(2), self.bias.chunk(2)
        return torch.cat([F.conv1d(x, wi, bi, padding=d, dilation=d)
                          for wi, bi, d in zip(w, b, (self.dilation[0], self.near), strict=True)], 1)


class Separable(nn.Module):
    def __init__(self, d):
        super().__init__()
        k, hidden = (3, 190) if d == 1 else (5, 189)
        self.norm = nn.LayerNorm(96)
        self.temporal = nn.Conv1d(96, 96, k, dilation=max(1, d//2), padding=d, groups=96, bias=False)
        self.expand = nn.Linear(96, hidden)
        self.point = nn.Linear(hidden, 96)

    def forward(self, h, valid):
        y = self.norm(h).to(h.dtype) * valid
        y = self.temporal(y.transpose(1, 2)).transpose(1, 2)
        return (h + self.point(F.gelu(self.expand(y)))) * valid


def add_skip(net):
    # Keep u's existing pre-hook on the final head unchanged. Only retain one scalar per token.
    local = net.local
    local.skip = nn.Linear(96, 1, bias=False)
    nn.init.zeros_(local.skip.weight)
    pending = []

    def project(module, args, out):
        pending.append(local.skip(out))

    def combine(module, args, out):
        return out + pending.pop()

    local.blocks[5].register_forward_hook(project)
    local.head.register_forward_hook(combine)


def model(arm, seed, stats, *, arch):
    if arch not in ARCHS or arm not in ("S", "H60"):
        raise ValueError((arch, arm))
    net = NoSV(arm, seed, stats)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed + 2)
        for i, (block, d) in enumerate(zip(net.local.blocks, net.dilations, strict=True)):
            if arch == "B":
                net.local.blocks[i] = Separable(d)
            elif arch == "A1" and d > 1:
                block.temporal = Parallel(block.temporal, d//2)
            elif arch.startswith("A2-") and d >= 16:
                block.temporal = Parallel(block.temporal, int(arch[3:])//20)
        if arch == "C" and arm == "H60":
            add_skip(net)
    return net


def run(arch):
    ctx = old.context(SEED)
    root = ROOT / arch
    extra = dict(backbone=arch, backbone_source=old.train.digest(__file__))
    if arch == "C":
        # Load the unchanged warm endpoint before attaching the new zero-initialized head.
        with patch.object(exp, "ROOT", old.ROOT):
            net, cfg, draws = exp.build(ctx, "B", "joint")
        add_skip(net)
        cfg.update(extra, initial=old.job.rf.old.state_digest(net),
                   parameters=sum(p.numel() for p in net.parameters()))
        old.fit(ctx, root / "B" / str(SEED) / "joint", net, cfg, draws)
        del net
    ctx[-1].update(extra)
    with (patch.object(exp.base, "NoSV", partial(model, arch=arch)),
          patch.object(exp, "ROOT", root), patch.object(old, "ROOT", root)):
        if arch != "C":
            for stage in ("warm", "joint"):
                old.fit(ctx, exp.folder_for("B", SEED, stage), *exp.build(ctx, "B", stage))
        old.fit(ctx, exp.folder_for("V", SEED, "extension"), *old.joint.build(ctx))
        old.fit(ctx, root / "Old90" / str(SEED), *old.continuation(ctx, "Old90"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=ARCHS)
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 9*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.arch)
