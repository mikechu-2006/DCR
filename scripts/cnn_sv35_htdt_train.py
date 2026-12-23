"""HT/DT arm. Reuse Pool30 A training, changing only train records and their clocks."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_sv35_raster import _length
from scripts import cnn_sv35_pool30_train as pool

exp, job, train = pool.exp, pool.job, pool.train
p4 = pool.old.p4
ROOT = p4.RUN_DIR / "htdt"
PLAN = ROOT / "plans"
TAG = 100_000_000
SPEED = (1.0, 1.5, 0.75)


def retime(events, rate):
    """Map both endpoints onto the same millisecond clock before phase augmentation."""
    out = events.copy()
    hold = out[:, 2] >= 0
    out[:, 0] = np.rint(events[:, 0] / rate)
    out[hold, 2] = np.maximum(out[hold, 0] + 1, np.rint(events[hold, 2] / rate))
    return out


def add_clocks(inputs, keys):
    cache = inputs.cache
    for key in sorted(keys):
        kind, chart = divmod(key, TAG)
        if chart not in cache._training or kind not in (0, 1, 2):
            raise ValueError("Out-of-partition chart or invalid rate")
        if kind:
            ev = retime(cache.events(chart), SPEED[kind])
            cache._events[key] = ev
            cache._training.add(key)
            cache.frames[key] = _length(ev)
            cache.notes[key] = cache.notes[chart]
            inputs.od[key] = inputs.od[chart]


def context(seed):
    path = PLAN / f"{seed}.npz"
    meta = job.read(PLAN / "plans.json")
    ref = meta["plans"][str(seed)]
    assert meta["protocol"] == p4.PROTOCOL and meta["manifest"] == train.digest(p4.SPLIT_INFO)
    assert ref["baseline"] == p4.manifest()["plans"][str(seed)]["sha256"]
    assert train.digest(path) == ref["sha256"]
    plan = exp.schedule.unpack(path)
    assert train.plan_digest(plan) == ref["digest"]
    with patch.object(exp.aug, "RandomView", partial(pool.PoolView, arm="A")):
        x, ids, old, original, stats, cfg = pool.old.context(seed)
    assert old["steps"][:2] == ref["steps"] and len(plan) == ref["steps"][-1]
    assert train.plan_digest(original[: len(plan)]) == ref["baseline"]
    assert [sum(len(z[3]) for z in plan[:n]) for n in ref["steps"]] == ref["views"]
    keys = {key for batch in plan for key in batch[0]}
    assert {key % TAG for key in keys}.issubset(ids["train"])
    assert {key // TAG for key in keys} == {0, 1, 2}
    add_clocks(x, keys)
    cfg.update(
        code="HA",
        variant_pool="A",
        ln_half=True,
        sigma_ms=0,
        pool_source=train.digest(pool.__file__),
        htdt_source=train.digest(__file__),
        htdt_manifest=train.digest(PLAN / "plans.json"),
        speed=list(SPEED),
        train_rows=meta["train"],
        schedule=ref["digest"],
    )
    return x, ids, ref, plan, stats, cfg


def run(seed):
    ctx = context(seed)
    with patch.object(exp, "ROOT", ROOT / "B"):
        for stage in ("warm", "joint"):
            model, cfg, draws = exp.build(ctx, "A", stage)
            if stage == "warm":
                assert cfg["initial"] == pool.INITIAL[seed]
            assert cfg["objective"] == "bt" and cfg["scale"] == 0.4 and cfg["random_mirror"] and cfg["jitter"]
            assert cfg["parameters"] == (503490 if stage == "warm" else 578274)
            folder = exp.folder_for("A", seed, stage)
            with job.lock(folder):
                if job.check(folder, cfg):
                    continue
                print("Starting HTDT", seed, stage, cfg["total_views"], cfg["initial"], flush=True)
                train.dump(folder / "config.json", cfg)
                model.to(job.DEVICE)
                opt = train.optimizer_for(model, stage)
                with exp.aug.views(ctx[0].cache, draws, cfg), patch.object(job, "finish", exp.finish):
                    job.fit(ctx, model, opt, folder, cfg, draws, include_train=False)
                assert job.check(folder, cfg) and ctx[0].cache.step is None
                print("Verified HTDT", seed, stage, flush=True)
                del model, opt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    run(parser.parse_args().seed)
