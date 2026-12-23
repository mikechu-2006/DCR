"""Verify both paired arms. Lock A995 validation slopes before any test evaluation."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nohh_train as run, cnn_sv35_period_eval as ref
from scripts import cnn_sv35_nohh_plan as schedule

ROOT, job, train = run.ROOT, run.job, run.train
VAL = ROOT / "validation.json"


def verify_new(seed):
    meta = job.read(ROOT / "plans/plans.json")
    path = ROOT / "plans" / f"{seed}.npz"
    info = meta["plans"][str(seed)]
    assert train.digest(path) == info["sha256"]
    assert meta["manifest"] == train.digest(ROOT / "manifest.json")
    manifest = job.read(ROOT / "manifest.json")
    assert manifest["plan_source"] == train.digest(schedule.__file__)
    assert manifest["sampler"] == train.digest(schedule.sampler.__file__)
    assert manifest["parent_sha"] == train.digest(schedule.nc.SPLIT_INFO)
    assert meta["protocol"] == manifest["protocol"] == run.PROTOCOL
    assert manifest["floor_exclusive"] == 0.90 and manifest["cap_pair_only"] == 0.995
    assert manifest["removed_periods"] == 0 and manifest["coverage"]["pairs"] == 7608061
    draws = run.exp.schedule.unpack(path)
    cut, end = info["steps"]
    assert len(draws) == end and train.plan_digest(draws) == info["digest"]
    seconds = 0.0
    for stage, lo, hi, seen in zip(("warm", "joint"), (0, cut), (cut, end), info["views"], strict=True):
        folder = ROOT / "BT/A" / str(seed) / stage
        old = ref.export.folder("A", seed).parent / stage
        reference = job.read(old / "result.json")["config"]
        row = job.read(folder / "result.json")
        cfg = row["config"]
        assert job.check(folder, cfg) and job.read(folder / "config.json") == cfg
        diff = {k for k in reference if cfg.get(k) != reference[k]}
        assert diff <= {
            "protocol",
            "manifest",
            "schedule",
            "plan",
            "train_rows",
            "old90_manifest",
            "parent",
            "parent_state",
            "total_views",
            "initial",
        }, diff
        assert cfg["protocol"] == run.PROTOCOL and cfg["manifest"] == meta["manifest"]
        assert cfg["seed"] == seed and cfg["nohh_source"] == train.digest(run.__file__)
        assert cfg["pool_source"] == train.digest(run.pool.__file__)
        assert cfg["objective"] == "bt" and cfg["ln_half"] and not cfg["sigma_ms"] and cfg["scale"] == 0.4
        assert cfg["plan"] == train.plan_digest(draws[lo:hi]) and cfg["schedule"] == info["digest"]
        assert cfg["offset"] == lo and cfg["steps"] == hi - lo and cfg["train_rows"] == meta["train"]
        assert cfg["total_views"] == seen == sum(len(item[3]) for item in draws[:hi])
        assert abs(seen - reference["total_views"]) < 100
        ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        model = run.exp.base.NoSV(cfg["arm"], seed, job.read(run.exp.base.moments.STATS))
        model.load_state_dict(ck["model"])
        assert ck["config"] == cfg and job.rf.old.state_digest(model) == row["state"]
        if stage == "warm":
            warm = row
            assert cfg["initial"] == run.pool.INITIAL[seed]
        else:
            assert cfg["parent"] == warm["files"]["final.pt"] and cfg["parent_state"] == warm["state"]
        seconds += row["seconds"]
    return dict(
        checkpoint=row["files"]["final.pt"],
        val=row["files"]["val_scores.csv"],
        schedule=info["digest"],
        seconds=seconds,
        views=seen,
        forwards=sum(len(r[0]) for r in draws),
    )


def predictions(arms, locked):
    scores, proof = {}, {}
    for arm in arms:
        for seed in range(3):
            key = f"{arm}{seed}"
            if arm == "A":
                proof[key] = ref.verify("A", seed)
                src = ref.export.folder("A", seed)
                label = "old"
            else:
                proof[key] = verify_new(seed)
                src = ROOT / "BT/A" / str(seed) / "joint"
                label = "BT"
            if locked is None:
                scores[key] = ref.read_score(src / "val_scores.csv", "val")
            else:
                assert proof[key] == locked["proof"][key]
                dest = ROOT / "export" / str(seed) / "predictions" / label
                path = dest / "test_scores.csv"
                meta = job.read(dest / "meta.json")
                expected = dict(
                    arm=label,
                    checkpoint=proof[key]["checkpoint"],
                    val=proof[key]["val"],
                    test=train.digest(path),
                    mass=run.held.MASS_SHA,
                    source=train.digest(run.held.__file__),
                )
                assert expected.items() <= meta.items()
                proof[key]["test"] = meta["test"]
                scores[key] = ref.read_score(path, "test")
    return scores, proof


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--test", metavar="LOCK_SHA256")
    group.add_argument("--baseline-only", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    sources = {
        Path(m.__file__).name: train.digest(m.__file__)
        for m in (ref, ref.cv, ref.target, ref.ev, ref.cv.study, run, run.held)
    }
    sources[Path(__file__).name] = train.digest(__file__)
    locked = None
    if args.test:
        if train.digest(VAL) != args.test:
            raise ValueError("Validation lock mismatch")
        locked = job.read(VAL)
        assert locked["sources"] == sources
    arms = "A" if args.baseline_only else "AN"
    scores, proof = predictions(arms, locked)
    result = dict(proof=proof, sources=sources, validation=args.test, arms=dict(A="Pool30 A", N="NoHH"))
    with patch.object(ref, "ARM_PAIRS", (("N", "A"),)):
        for mode in ("full", "dan"):
            result[mode] = ref.evaluate(arms, scores, mode, locked)
    if not args.baseline_only:
        dest = VAL if locked is None else ROOT / "evaluation.json"
        train.dump(dest, result)
        print(dest, train.digest(dest))


if __name__ == "__main__":
    main()
