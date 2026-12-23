"""Pool30 A with a replacement train-only schedule, followed by label-free inference."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_pool30_train as pool, cnn_sv35_combo92_export as held

exp, train, job = pool.exp, pool.train, pool.job
ROOT = exp.p4.RUN_DIR / "nohh"
PLAN = ROOT / "plans"
PROTOCOL = "cnn_p4_fixed180_nohh_s1_sv35"


def context(seed):
    meta = job.read(PLAN / "plans.json")
    ref = meta["plans"][str(seed)]
    path = PLAN / f"{seed}.npz"
    manifest = job.read(ROOT / "manifest.json")
    assert meta["protocol"] == manifest["protocol"] == PROTOCOL
    assert manifest["coverage"]["pairs"] == 7608061 and manifest["floor_exclusive"] == 0.9
    assert manifest["cap_pair_only"] == 0.995 and manifest["removed_periods"] == 0
    assert train.digest(ROOT / "manifest.json") == meta["manifest"] and train.digest(path) == ref["sha256"]
    draws = exp.schedule.unpack(path)
    assert train.plan_digest(draws) == ref["digest"]
    with patch.object(exp.aug, "RandomView", partial(pool.PoolView, arm="A")):
        inputs, ids, old, _, stats, cfg = pool.old.context(seed)
    assert inputs.cache.both and not inputs.cache.sigma
    assert old["steps"][:2] == ref["steps"] and len(draws) == ref["steps"][1]
    assert [sum(len(row[3]) for row in draws[:n]) for n in ref["steps"]] == ref["views"]
    assert {i for row in draws for i in row[0]}.issubset(ids["train"])
    assert all(np.isclose(w.sum(), 1.0) and (w > 0).all() and not np.any(a == b) for _, a, b, y, w in draws)
    cfg.pop("old90_manifest")
    cfg.update(
        code="HA",
        variant_pool="A",
        ln_half=True,
        sigma_ms=0,
        pool_source=train.digest(pool.__file__),
        nohh_source=train.digest(__file__),
        protocol=PROTOCOL,
        manifest=meta["manifest"],
        train_rows=meta["train"],
        schedule=ref["digest"],
    )
    return inputs, ids, ref, draws, stats, cfg


def run(seed):
    ctx = context(seed)
    with patch.object(exp, "ROOT", ROOT / "BT"):
        for stage in ("warm", "joint"):
            model, cfg, draws = exp.build(ctx, "A", stage)
            parent = job.read(pool.ROOT / "A" / "A" / str(seed) / stage / "result.json")["config"]
            for key in (
                "steps",
                "offset",
                "seed",
                "arm",
                "initial" if stage == "warm" else "parameters",
                "scale",
                "power",
                "sv",
                "od_input",
                "phase_ms",
                "precision",
                "events",
                "stats",
                "random_mirror",
                "mirror_prob",
                "jitter",
                "ln_half",
                "sigma_ms",
                "end_lr",
                "objective",
                "sources",
                "pool_source",
            ):
                if cfg[key] != parent[key]:
                    raise ValueError(f"Pool30 mismatch: {key}")
            assert cfg["objective"] == "bt" and abs(cfg["total_views"] - parent["total_views"]) < 100
            folder = exp.folder_for("A", seed, stage)
            with job.lock(folder):
                if job.check(folder, cfg):
                    continue
                train.dump(folder / "config.json", cfg)
                print("Starting", seed, stage, cfg["initial"], cfg["steps"], cfg["total_views"], flush=True)
                model.to(job.DEVICE)
                opt = train.optimizer_for(model, stage)
                with exp.aug.views(ctx[0].cache, draws, cfg), patch.object(job, "finish", exp.finish):
                    job.fit(ctx, model, opt, folder, cfg, draws, include_train=False)
                assert job.check(folder, cfg) and ctx[0].cache.step is None
                print("Verified", seed, stage, flush=True)
                del model, opt


def export(seed):
    def folder(arm):
        base = pool.ROOT / "A" if arm == "old" else ROOT / "BT"
        return base / "A" / str(seed) / "joint"

    with (
        patch.object(held, "folder", folder),
        patch.object(held.run, "SEED", seed),
        patch.object(held.run, "ROOT", ROOT / "export" / str(seed)),
    ):
        held.score(["old", "BT"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    run(args.seed)
    export(args.seed)
