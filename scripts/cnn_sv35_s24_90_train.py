"""Continue the verified S24 model, including u and BT log scale, without resetting augmentation."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_s24_train as s

f, job, train = s.f, s.job, s.train
ROOT = s.ROOT / "to90"
PLAN = ROOT / "plans"
RESERVED = "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5"


def build(seed):
    ctx = f.context("D", seed)
    root = s.ROOT / "D/bt" / str(seed)
    parent = job.read(root / "result.json")
    cfg = parent["config"]
    meta = job.read(PLAN / "plans.json")
    ref = meta["plans"][str(seed)]
    assert meta["train"] == cfg["train_rows"] and meta["factor"] == train.digest(
        Path(f.__file__).with_name("cnn_sv35_factor_plan.py")
    )
    assert all(cfg[k] == v for k, v in ctx[-1].items())
    assert cfg["s24_source"] == train.digest(s.__file__)
    assert cfg["s24_manifest"] == train.digest(s.PLAN / "plans.json")
    assert cfg["target"] == 50 and cfg["warmup"] == "S24" and cfg["objective"] == "bt"
    assert job.check(root, cfg) and cfg["offset"] + cfg["steps"] == ref["offset"]
    assert parent["files"]["final.pt"] == ref["parent"]
    ck = torch.load(root / "final.pt", map_location="cpu", weights_only=True)
    net = f.exp.base.NoSV("H60", seed, ctx[4])
    f.attach(net)
    net.load_state_dict(ck["model"])
    assert (
        ck["config"] == cfg
        and job.rf.old.state_digest(net) == ref["parent_state"] == parent["state"]
    )
    assert net.link.tolist() == parent["link"] and parent["link"][1] == 0
    path = PLAN / f"{seed}.npz"
    assert train.digest(path) == ref["sha256"]
    draws = f.exp.schedule.unpack(path)
    assert len(draws) == 7042 and train.plan_digest(draws) == ref["digest"]
    assert {c for ids, *_ in draws for c in ids}.issubset(ctx[1]["train"])
    assert sum(len(row[3]) for row in draws) + cfg["total_views"] == ref["total"]
    for ids, i, j, y, w in draws:
        assert (
            (i != j).all()
            and np.isin(y, [0, 0.5, 1]).all()
            and (w > 0).all()
            and np.isclose(w.sum(), 1)
        )
    info = dict(
        cfg,
        target=90,
        stage="budget",
        offset=ref["offset"],
        steps=len(draws),
        total_views=ref["total"],
        parent=ref["parent"],
        parent_state=parent["state"],
        initial=parent["state"],
        link_init=parent["link"],
        schedule=ref["digest"],
        plan=ref["digest"],
        parent_schedule=ref["prefix"],
        to90_source=train.digest(__file__),
        to90_manifest=train.digest(PLAN / "plans.json"),
    )
    return ctx, net, info, draws


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=range(3))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if not args.check:
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        assert gpu.startswith("GPU-") and "," not in gpu and gpu != RESERVED
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
    ctx, net, info, draws = build(args.seed)
    print("Verified parent", info["initial"], info["total_views"], flush=True)
    if not args.check:
        with (
            patch.object(f, "context", return_value=ctx),
            patch.object(f, "build", return_value=(net, info, draws)),
            patch.object(f, "folder", return_value=ROOT / str(args.seed)),
        ):
            f.run("D", args.seed, "bt")


if __name__ == "__main__":
    main()
