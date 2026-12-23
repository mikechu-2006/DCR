"""Train Pool30 A with only the A995 period selection changed."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_pool30_train as pool  # noqa: E402

exp, job, train = pool.exp, pool.job, pool.train
ROOT = pool.old.p4.RUN_DIR / "period"
PLAN = ROOT / "plans"
ARMS = ("B", "C")


def context(arm, seed):
    folder = PLAN / arm
    meta = job.read(folder / "plans.json")
    ref = meta["plans"][str(seed)]
    path = folder / f"{seed}.npz"
    assert meta["protocol"] == pool.old.p4.PROTOCOL and meta["rule"] == arm
    assert meta["manifest"] == train.digest(pool.old.p4.SPLIT_INFO)
    assert ref["baseline"] == pool.old.p4.manifest()["plans"][str(seed)]["sha256"]
    assert meta["source"] == train.digest(Path(__file__).with_name("cnn_sv35_period_plan.py"))
    assert train.digest(path) == ref["sha256"]
    draws = exp.schedule.unpack(path)
    assert train.plan_digest(draws) == ref["digest"]
    with patch.object(exp.aug, "RandomView", partial(pool.PoolView, arm="A")):
        x, ids, old, _, stats, cfg = pool.old.context(seed)
    assert old["steps"][:2] == ref["steps"] and len(draws) == ref["steps"][1]
    assert [sum(len(row[3]) for row in draws[:n]) for n in ref["steps"]] == ref["views"]
    assert {k for row in draws for k in row[0]}.issubset(ids["train"])
    assert all(
        np.isclose(w.sum(), 1.0) and (w > 0).all() and not np.any(a == b) for _, a, b, y, w in draws
    )

    cfg.update(
        code="HA",
        variant_pool="A",
        ln_half=True,
        sigma_ms=0,
        pool_source=train.digest(pool.__file__),
        period_source=train.digest(__file__),
        period_rule=arm,
        period_manifest=train.digest(folder / "plans.json"),
        protocol=meta["protocol"],
        manifest=meta["manifest"],
        train_rows=meta["train"],
        schedule=ref["digest"],
    )
    return x, ids, ref, draws, stats, cfg


def run(arm, seed):
    ctx = context(arm, seed)
    with patch.object(exp, "ROOT", ROOT / arm):
        for stage in ("warm", "joint"):
            model, cfg, draws = exp.build(ctx, "A", stage)
            if stage == "warm":
                assert cfg["initial"] == pool.INITIAL[seed]
            assert cfg["objective"] == "bt" and cfg["scale"] == 0.4
            assert cfg["parameters"] == (503490 if stage == "warm" else 578274)
            folder = exp.folder_for("A", seed, stage)
            with job.lock(folder):
                if job.check(folder, cfg):
                    continue
                train.dump(folder / "config.json", cfg)
                print("Starting", arm, stage, cfg["initial"], cfg["steps"], cfg["total_views"], flush=True)
                model.to(job.DEVICE)
                opt = train.optimizer_for(model, stage)
                with (
                    exp.aug.views(ctx[0].cache, draws, cfg),
                    patch.object(job, "finish", exp.finish),
                ):
                    job.fit(ctx, model, opt, folder, cfg, draws, include_train=False)
                assert job.check(folder, cfg) and ctx[0].cache.step is None
                print("Verified", arm, stage, flush=True)
                del model, opt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=range(3))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    args = parser.parse_args()
    run(args.arm, args.seed)
