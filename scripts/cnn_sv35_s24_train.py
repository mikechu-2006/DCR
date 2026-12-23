"""Train S24 on anonymous warmups with unchanged Factor50 D joint/extension."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_train as f

ROOT = f.p4.RUN_DIR / "gap_order/S24"
PLAN = ROOT / "plans"
job, train = f.job, f.train


def prepare(seed):
    meta = job.read(PLAN / "plans.json")
    entry = meta["plans"][str(seed)]
    assert meta["factor"] == train.digest(f.__file__)
    assert meta["train"] == f.clean.manifest()["train"]
    assert meta["protocol"] == f.p4.PROTOCOL and meta["band"] == [2, 4]

    def unpack(path, ref):
        assert train.digest(path) == ref["sha256"]
        draws = f.exp.schedule.unpack(path)
        assert train.plan_digest(draws) == ref["digest"]
        return draws

    warm = unpack(PLAN / f"{seed}.npz", entry)
    folder = f.p4.RUN_DIR / "lambda30/plans/L1"
    ref = job.read(folder / "plans.json")["plans"][str(seed)]
    old = unpack(folder / f"{seed}.npz", ref)
    cut = ref["steps"][0]
    assert ref["digest"] == entry["baseline"] and len(warm) == cut
    assert all(
        len(item[3]) == len(orig[3]) for item, orig in zip(warm, old[:cut], strict=True)
    )
    for ids, i, j, y, w in warm:
        assert len(ids) == len(set(ids)) and (i != j).all()
        assert (
            np.isin(y, [0, 0.5, 1]).all() and (w > 0).all() and np.isclose(w.sum(), 1.0)
        )
        assert set(np.r_[i, j]) == set(range(len(ids)))
    draws = warm + old[cut:]
    assert train.plan_digest(draws[cut:]) == entry["joint"]
    assert train.plan_digest(draws) == entry["prefix"]["digest"]
    assert (
        ref["steps"] == entry["prefix"]["steps"]
        and ref["views"] == entry["prefix"]["views"]
    )
    x, ids, extref, ext, stats, common = f.context("D", seed)
    assert {t for row in draws for t in row[0]}.issubset(ids["train"])
    assert (
        extref["parent"]["digest"] == ref["digest"]
        and extref["digest"] == entry["extension"]
    )
    assert train.plan_digest(draws + ext) == entry["through"]
    assert (
        len(draws + ext) == entry["steps50"]
        and sum(len(a[3]) for a in draws + ext) == entry["total"]
    )
    common.update(
        warmup="S24",
        s24_source=train.digest(__file__),
        s24_manifest=train.digest(PLAN / "plans.json"),
    )
    early = (
        x,
        ids,
        entry["prefix"],
        draws,
        stats,
        dict(common, schedule=entry["prefix"]["digest"]),
    )
    late = (x, ids, dict(extref, parent=entry["prefix"]), ext, stats, common)
    return early, late


def run(seed, check=False):
    early, late = prepare(seed)
    if check:
        model, cfg, draws = f.exp.build(early, "A", "warm")
        assert cfg["initial"] == f.pool.INITIAL[seed]
        print(
            "verified", seed, cfg["initial"], len(draws), late[2]["digest"], flush=True
        )
        return
    with (
        patch.object(f.period, "ROOT", ROOT),
        patch.object(f.period, "context", lambda arm, s: early),
    ):
        f.period.run("D", seed)
    parent = ROOT / "D/A" / str(seed) / "joint"
    with (
        patch.object(f, "parent_folder", lambda arm, s: parent),
        patch.object(f, "context", lambda arm, s: late),
        patch.object(f, "folder", lambda arm, s, objective: ROOT / "D/bt" / str(seed)),
    ):
        f.run("D", seed, "bt")
    print("S24 verified", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not args.check:
        visible = os.environ["CUDA_VISIBLE_DEVICES"]
        if (
            "," in visible
            or not visible.startswith("GPU-")
            or visible == "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5"
        ):
            raise SystemExit("Expected a single non-reserved GPU UUID")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 7 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        )
    run(args.seed, args.check)
