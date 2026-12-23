"""Matched full-width M / H60 with one random view per chart and optimizer step."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import hashlib
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_sv35_raster import RasterCache
from scripts import cnn_sv35_equiv_train as eq

job, base, train = eq.job, eq.base, eq.train
CODES = ("MA", "HA")


class RandomView(RasterCache):
    """Mirror all three four-lane inputs jointly. Never reflect the time axis."""

    def __init__(self, archive, seed):
        super().__init__(archive=archive, seed=seed, jitter=True)

    def reflected(self, chart):
        if self.step is None or chart not in self._training:
            return False
        key = f"mirror/{self.seed}/{self.step}/{chart}".encode("ascii")
        return bool(hashlib.blake2b(key, digest_size=8).digest()[0] & 1)

    def batch(self, ids):
        x, _, p, n = super().batch(ids)
        flip = [j for j, key in enumerate(ids) if self.reflected(key)]
        if flip:
            x[flip, :12] = x[flip, :12].unflatten(1, (3, 4)).flip(2).flatten(1, 2)
        return x, None, p, n


def prepare(code, seed, archive):
    if code not in CODES:
        raise ValueError("Expected MA or HA")
    # Use the same validated raster-data preparation as MC/HC without changing
    # those running trainers or their source hashes.
    with patch.object(eq, "HardCache", partial(RandomView, seed=seed)):
        ctx = eq.prepare(code[0] + "C", seed, archive)
    ctx[-1].update(code=code, c2=False, jitter=True, random_mirror=True, mirror_prob=.5,
                   phase_ms=20, soft=False, soft_pool=False, views_per_chart=1)
    ctx[-1]["sources"]["scripts/cnn_sv35_augment_train.py"] = train.digest(__file__)
    return ctx


def build(ctx, stage, warm=None):
    if ctx[-1]["code"] not in CODES or ctx[-1]["c2"] or ctx[-1]["relative"]:
        raise ValueError("Expected an untied augmentation control")
    with patch.object(eq, "C2NoSV", base.NoSV):
        model, cfg, plan = eq.build(ctx, stage, warm)
    if type(model) is not base.NoSV or cfg["parameters"] != (578274 if cfg["arm"] == "H60" else 503490):
        raise ValueError("Unexpected backbone")
    return model, cfg, plan


@contextmanager
def views(cache, plan, cfg):
    # job.fit reuses the original item objects, including upon restart.
    absolute = {id(item): cfg["offset"] + i for i, item in enumerate(plan)}
    if len(absolute) != len(plan):
        raise ValueError("Repeated batch identity")
    original = train.train_step
    tick = time.monotonic()

    def step(model, opt, inputs, item, device, max_frames):
        idx = absolute[id(item)]
        cache.set_step(idx)
        try:
            result = original(model, opt, inputs, item, device, max_frames)
        finally:
            cache.set_step(None)
        i = idx + 1 - cfg["offset"]
        if i in (1, 10) or i % 100 == 0:
            print("Batch", i, "loss", round(result[0], 6), "norm", round(result[1], 4),
                  "peakGiB", round(torch.cuda.max_memory_allocated() / 2**30, 2),
                  "elapsed", round(time.monotonic() - tick, 2), flush=True)
        return result

    with patch.object(train, "train_step", step):
        yield


def run(code, seed, archive):
    root = eq.OUTPUT / code / str(seed)
    with job.lock(root):
        ctx = prepare(code, seed, archive)
        warm = None
        for stage in ("warm", "joint"):
            folder = root / stage
            folder.mkdir(exist_ok=True)
            model, cfg, plan = build(ctx, stage, warm)
            if not job.check(folder, cfg):
                print("Starting", code, seed, stage, cfg["arm"], cfg["parameters"], cfg["views"], flush=True)
                model.to(job.DEVICE)
                opt = train.optimizer_for(model, stage)
                with views(ctx[0].cache, plan, cfg):
                    job.fit(ctx, model, opt, folder, cfg, plan, include_train=False)
                del opt
            if ctx[0].cache.step is not None or not job.check(folder, cfg):
                raise RuntimeError(f"Incomplete {folder}")
            print("Verified", code, seed, stage, job.read(folder / "result.json")["val"], flush=True)
            warm = folder, cfg
            del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=CODES)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 9 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.code, args.seed, args.archive)
