"""Compare one 400k cosine continuation of HA seed 0 with two 200k restarts."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_extension as ext

ROOT = ext.aug.eq.OUTPUT / "long_cosine"
CONTROL = ext.ROOT
prepare_first = ext.prepare


def prepare(ctx, target):
    if ctx[-1]["seed"] != 0 or target != 70:
        raise ValueError("This trial is restricted to HA seed 0 at 700k")
    model, cfg, first = prepare_first(ctx, 50)
    second, offset, before, prefix, through = ext.schedule(0, 70)
    a, b = (ext.job.read(CONTROL / str(t) / "0/config.json") for t in (50, 70))
    if a != cfg or (offset, before, prefix) != (a["offset"] + a["steps"], a["total_views"], a["through"]):
        raise ValueError("Start, sampling prefix or augmentation setup differs from the control")
    extra = sum(len(x[1]) for x in second)
    expected = dict(a, target=70, offset=offset, views=extra, total_views=before + extra,
                    plan=ext.train.plan_digest(second), prefix=prefix, through=through,
                    milestones={k: v + 20 for k, v in a["milestones"].items()})
    if len(second) != len(first) or any(b[k] != v for k, v in expected.items() if k not in ("parent", "initial")):
        raise ValueError("Second half differs from the control")
    plan = first + second
    milestones = dict(a["milestones"])
    milestones[str(len(first))] = 50
    milestones.update({str(len(first) + int(k)): v for k, v in b["milestones"].items()})
    cfg.update(target=70, recipe="joint-lower-long", steps=len(plan), views=a["views"] + extra,
               total_views=b["total_views"], plan=ext.train.plan_digest(plan), through=through,
               intermediate=sorted(map(int, milestones)), milestones=milestones,
               runner=a["script"], script=ext.train.digest(__file__))
    return model, cfg, plan


def run(archive):
    # A single fit() owns the optimizer and schedules its rate over the combined plan.
    with patch.object(ext, "ROOT", ROOT), patch.object(ext, "prepare", prepare):
        ext.run(0, 70, archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 9 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.archive)
