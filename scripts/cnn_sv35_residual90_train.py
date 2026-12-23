"""Matched warmup study on locked L1 draws, followed by Factor50 D and the S24 7042-step tail."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_train as f

train, job = f.train, f.job
ROOT = f.p4.RUN_DIR / "gap_order/residual90"
PLAN = ROOT / "plans"
TAIL = ROOT.parent / "S24/to90/plans"
ARMS = ("Base", "Residual", "Confidence", "Random")
RESERVED = "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5"


def folder(arm, seed, stage, local=False):
    if stage == "budget":
        return ROOT / arm / "to90" / str(seed)
    if stage == "extension":
        base = (
            ROOT / arm
            if arm != "Base"
            else (f.ROOT / "replica84" if local and seed == 2 else f.ROOT)
        )
        return base / "D/bt" / str(seed)
    base = ROOT / arm / "D" if arm != "Base" else f.p4.RUN_DIR / "lambda30/L1"
    return base / "A" / str(seed) / stage


def contexts(arm, seed):
    x, ids, ex, ext, stats, common = f.context("D", seed)
    src = f.p4.RUN_DIR / "lambda30/plans/L1"
    ref = job.read(src / "plans.json")["plans"][str(seed)]
    assert (
        ref["digest"] == ex["parent"]["digest"]
        and ref["steps"] == ex["parent"]["steps"]
    )
    path = src / f"{seed}.npz"
    assert train.digest(path) == ref["sha256"]
    draws = f.exp.schedule.unpack(path)
    assert train.plan_digest(draws) == ref["digest"]
    cut = ref["steps"][0]
    joint = train.plan_digest(draws[cut:])
    if arm != "Base":
        m = job.read(PLAN / "manifest.json")
        entry = m["plans"][str(seed)]
        assert m["train"] == common["train_rows"] and entry["baseline"] == ref["digest"]
        path = PLAN / f"{seed}.npz"
        assert train.digest(path) == entry["sha"]
        with np.load(path) as data:
            weights = data[arm]
        assert (
            weights.dtype == np.float32
            and (weights > 0).all()
            and len(weights) == ref["views"][0]
        )
        start = 0
        for pos in range(cut):
            row = draws[pos]
            w = weights[start : start + len(row[-1])]
            assert np.isclose(w.sum(), 1)
            draws[pos] = (*row[:-1], w)
            start += len(w)
        assert start == len(weights) and train.plan_digest(draws[:cut]) == entry[arm]
        common.update(
            warmup=arm,
            residual_source=train.digest(__file__),
            residual_manifest=train.digest(PLAN / "manifest.json"),
        )
    assert train.plan_digest(draws[cut:]) == joint
    prefix = dict(ex["parent"], digest=train.plan_digest(draws))
    early = (x, ids, prefix, draws, stats, dict(common, schedule=prefix["digest"]))
    late = (x, ids, dict(ex, parent=prefix), ext, stats, common)
    return early, late


def budget(arm, seed, early, late, local=False):
    src = folder(arm, seed, "extension", local)
    parent = job.read(src / "result.json")
    cfg = parent["config"]
    assert all(cfg[k] == v for k, v in late[-1].items())
    assert (
        cfg["parent_schedule"] == early[2]["digest"]
        and cfg["plan"] == late[2]["digest"]
    )
    assert cfg["target"] == 50 and cfg["objective"] == "bt" and job.check(src, cfg)
    assert cfg["parent"] == train.digest(folder(arm, seed, "joint", local) / "final.pt")
    ck = torch.load(src / "final.pt", map_location="cpu", weights_only=True)
    net = f.exp.base.NoSV("H60", seed, late[4])
    f.attach(net)
    net.load_state_dict(ck["model"])
    assert ck["config"] == cfg and job.rf.old.state_digest(net) == parent["state"]
    assert net.link.tolist() == parent["link"] and parent["link"][1] == 0
    meta = job.read(TAIL / "plans.json")
    ref = meta["plans"][str(seed)]
    path = TAIL / f"{seed}.npz"
    assert train.digest(path) == ref["sha256"] and meta["train"] == cfg["train_rows"]
    draws = f.exp.schedule.unpack(path)
    assert len(draws) == 7042 and train.plan_digest(draws) == ref["digest"]
    assert {i for row in draws for i in row[0]}.issubset(late[1]["train"])
    assert ref["offset"] == cfg["offset"] + cfg["steps"]
    assert sum(len(row[3]) for row in draws) + cfg["total_views"] == ref["total"]
    info = dict(
        cfg,
        stage="budget",
        target=90,
        steps=len(draws),
        offset=ref["offset"],
        total_views=ref["total"],
        parent=parent["files"]["final.pt"],
        parent_state=parent["state"],
        initial=parent["state"],
        link_init=parent["link"],
        plan=ref["digest"],
        schedule=ref["digest"],
        parent_schedule=train.plan_digest(early[3] + late[3]),
        to90_source=train.digest(__file__),
        to90_manifest=train.digest(TAIL / "plans.json"),
        study_arm=arm,
    )
    return net, info, draws


def run(arm, seed, check):
    early, late = contexts(arm, seed)
    if check:
        if arm == "Base":
            _, cfg, _ = budget(arm, seed, early, late, True)
        else:
            _, cfg, _ = f.exp.build(early, "A", "warm")
            assert cfg["initial"] == f.pool.INITIAL[seed]
        print(arm, seed, cfg["steps"], cfg["total_views"], cfg["plan"], flush=True)
        return
    if arm != "Base":
        with (
            patch.object(f.period, "ROOT", ROOT / arm),
            patch.object(f.period, "context", return_value=early),
        ):
            f.period.run("D", seed)
        with (
            patch.object(f, "parent_folder", return_value=folder(arm, seed, "joint")),
            patch.object(f, "context", return_value=late),
            patch.object(f, "folder", return_value=folder(arm, seed, "extension")),
        ):
            f.run("D", seed, "bt")
    built = budget(arm, seed, early, late)
    with (
        patch.object(f, "context", return_value=late),
        patch.object(f, "build", return_value=built),
        patch.object(f, "folder", return_value=folder(arm, seed, "budget")),
    ):
        f.run("D", seed, "bt")
    print("verified", arm, seed, built[1]["total_views"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("seed", type=int, choices=range(3))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if not args.check:
        visible = os.environ["CUDA_VISIBLE_DEVICES"]
        if not visible.startswith("GPU-") or "," in visible or visible == RESERVED:
            raise ValueError("GPU reserved or invalid")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
    run(args.arm, args.seed, args.check)
