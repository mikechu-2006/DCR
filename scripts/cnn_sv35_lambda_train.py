"""A995 period C, paired Pool30 A draws. This worker sees anonymous plans only."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_period_train as run, cnn_sv35_period_export as export

ROOT = run.ROOT.parent / "lambda30"
ARMS = ("L1", "L3", "Gentle")
train, job, exp = run.train, run.job, run.exp
base_context = run.context


def checked_plan(arm, seed):
    folder = ROOT / "plans" / arm
    meta = job.read(folder / "plans.json")
    ref = meta["plans"][str(seed)]
    path = folder / f"{seed}.npz"
    prior = run.PLAN / "C/plans.json"
    control = job.read(prior)
    baseline = control["plans"][str(seed)]
    assert (
        meta["period_manifest"] == train.digest(prior)
        and meta["period"] == "C"
        and meta["policy"] == arm
    )
    assert meta["train"] == control["train"] and meta["manifest"] == control["manifest"]
    assert meta["planner"] == train.digest(
        Path(__file__).with_name("cnn_sv35_lambda_plan.py")
    )
    assert (
        ref["baseline"] == baseline["digest"]
        and ref["steps"] == baseline["steps"]
        and ref["views"] == baseline["views"]
    )
    assert train.digest(path) == ref["sha256"]
    draws = exp.schedule.unpack(path)
    assert train.plan_digest(draws) == ref["digest"] and len(draws) == ref["steps"][-1]
    with np.load(path) as new, np.load(prior.with_name(f"{seed}.npz")) as old:
        np.testing.assert_array_equal(new["pi"], old["pi"])
        assert set(np.unique(new["y"])).issubset({0.0, 0.5, 1.0})
        assert np.all(new["w"] > 0) and (new["a"] != new["b"]).all()
        np.testing.assert_allclose(
            np.add.reduceat(new["w"].astype(float), new["pi"][:-1]), 1.0, atol=1e-6
        )
    return ref, draws


def context(arm, seed):
    x, ids, _, _, stats, cfg = base_context("C", seed)
    ref, draws = checked_plan(arm, seed)
    assert {k for item in draws for k in item[0]}.issubset(ids["train"])
    cfg.update(
        schedule=ref["digest"],
        sampling_arm=arm,
        sampling_source=train.digest(__file__),
        sampling_manifest=train.digest(ROOT / "plans" / arm / "plans.json"),
    )
    return x, ids, ref, draws, stats, cfg


def endpoint(arm, seed, stats):
    folder = export.folder(arm, seed)
    result = job.read(folder / "result.json")
    cfg = result["config"]
    ref, _ = checked_plan(arm, seed)
    assert (
        cfg["period_rule"] == "C"
        and cfg["sampling_arm"] == arm
        and cfg["sampling_source"] == train.digest(__file__)
    )
    assert (
        cfg["schedule"] == ref["digest"]
        and cfg["steps"] + cfg["offset"] == ref["steps"][-1]
    )
    assert cfg["total_views"] == ref["views"][-1] and cfg["seed"] == seed
    assert (
        cfg["objective"] == "bt"
        and cfg["ln_half"]
        and cfg["sigma_ms"] == 0
        and cfg["scale"] == 0.4
    )
    assert job.check(folder, cfg)
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    model = exp.base.NoSV("H60", seed, stats)
    model.load_state_dict(ck["model"])
    assert ck["config"] == cfg and job.rf.old.state_digest(model) == result["state"]
    return model.eval(), result["files"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("seed", type=int, choices=range(3))
    args = parser.parse_args()
    os.umask(0o077)
    assert os.environ["CUDA_VISIBLE_DEVICES"] not in {
        "3",
        "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5",
    }
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 10 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    with patch.object(run, "ROOT", ROOT), patch.object(run, "context", context):
        run.run(args.arm, args.seed)
    with patch.object(export, "ROOT", ROOT), patch.object(export, "endpoint", endpoint):
        export.score(args.seed, [args.arm])
