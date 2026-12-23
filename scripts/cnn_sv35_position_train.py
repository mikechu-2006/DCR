"""Seed-1 Pre160 and Post160 using the same pooling and training schedule as D0."""
import argparse
from functools import partial
import hashlib
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_depth_train as ref

old, exp, train, job = ref.old, ref.exp, ref.train, ref.job
bb = ref.depth.bb
ROOT = old.p4.RUN_DIR / "position"
SEED = 1
ARMS = {"Pre160": (5, 6), "Post160": (11, 12)}


def build(arm, seed, stats, *, position):
    if arm not in ("S", "H60"):
        raise ValueError(arm)
    net = bb.NoSV(arm, seed, stats)
    with torch.random.fork_rng(devices=[]):
        for number in ARMS[position]:
            block = net.local.blocks[number-1]
            block.temporal = bb.Parallel(block.temporal, 8)
    return net


def metadata(arm):
    # The two servers have different default seeds in the original backbone script.
    # Only its Parallel class is reused here. NoSV's source is pinned by old.context.
    return dict(position=arm, parallel_blocks=list(ARMS[arm]), near_ms=160, blocks=12,
                h60_field=6001, ln_half=True, sigma_ms=0, variant_pool="A",
                position_source=train.digest(__file__), depth_source=train.digest(ref.__file__),
                pool_source=train.digest(ref.pool.__file__),
                parallel_sha256=hashlib.sha256(inspect.getsource(bb.Parallel).encode()).hexdigest())


def run(arm):
    ctx = ref.context()
    ctx[-1].update(metadata(arm))
    root = ROOT / arm
    with (patch.object(exp.base, "NoSV", partial(build, position=arm)),
          patch.object(exp, "ROOT", root), patch.object(old, "ROOT", root)):
        for stage in ("warm", "joint"):
            old.fit(ctx, exp.folder_for("B", SEED, stage), *exp.build(ctx, "B", stage))
        with patch.object(exp, "finish", ref.finish), patch.object(old.prior, "finish", ref.finish):
            old.fit(ctx, exp.folder_for("V", SEED, "extension"), *old.joint.build(ctx))
            old.fit(ctx, root/"Old90"/str(SEED), *old.continuation(ctx, "Old90"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 11*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.arm)
