"""Fixed 3-seed paired evaluation. Lock original A995 validation before reading test."""

import argparse
import os
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_htdt_export as export, cnn_sv35_htdt_plan as plan, cnn_sv35_period_eval as paired

run = export.run
p4, train, job, ROOT = run.p4, run.train, run.job, run.ROOT
VAL = ROOT / "validation.json"


def proof(arm, seed, draws):
    remote = ROOT / "remote"
    folder = export.folder(remote / ("pool30" if arm == "A" else "htdt"), arm, seed)
    res = export.verify(folder, arm, seed)
    ref = p4.manifest()["plans"][str(seed)]
    cut = ref["warm"][0]
    assert len(draws) == ref["end"][0] and train.plan_digest(draws) == res["config"]["schedule"]
    total = 0.0
    for name, part in (("warm", draws[:cut]), ("joint", draws[cut:])):
        stage = folder.parent / name
        rpt = job.read(stage / "result.json")
        cfg = rpt["config"]
        total += rpt["seconds"]
        assert cfg["plan"] == train.plan_digest(part) and res["runtime"] == rpt["runtime"]
        for key, h in cfg["sources"].items():
            assert train.digest(p4.ROOT / key) == h
        ck = torch.load(stage / "final.pt", weights_only=True, map_location="cpu")
        model = run.exp.base.NoSV(cfg["arm"], seed, job.read(run.exp.base.moments.STATS))
        model.load_state_dict(ck["model"])
        assert ck["config"] == cfg and job.rf.old.state_digest(model) == rpt["state"]
        orig = job.read(export.folder(remote / "pool30", "A", seed).parent / name / "config.json")
        changed = {k for k in cfg.keys() | orig.keys() if cfg.get(k) != orig.get(k)}
        assert changed <= {
            "train_rows",
            "schedule",
            "plan",
            "total_views",
            "htdt_source",
            "htdt_manifest",
            "speed",
            "initial",
            "parent",
            "parent_state",
        }, changed
    return folder, dict(
        checkpoint=res["files"]["final.pt"],
        val=res["files"]["val_scores.csv"],
        runtime=res["runtime"],
        seconds=total,
        views=sum(len(z[3]) for z in draws),
        forwards=sum(len(z[0]) for z in draws),
    )


def collect(locked):
    scores, artifacts = {}, {}
    meta = job.read(run.PLAN / "plans.json")
    rows, cut = plan.records()
    assert p4.rows_hash(rows) == meta["train"] and plan.inventory(rows) == meta["inventory"]
    assert meta["source"] == train.digest(plan.__file__) and meta["data_source"] == train.digest(
        plan.data.__file__
    )
    assert meta["sources"] == job.read(ROOT / "sources.json")
    for seed in range(3):
        ref = meta["plans"][str(seed)]
        assert train.digest(run.PLAN / f"{seed}.npz") == ref["sha256"]
        a, b, shared = plan.couple(rows, cut, seed, ref["steps"][1])
        assert shared == ref["shared"] and train.plan_digest(b) == ref["digest"]
        for arm, draws in (("A", a), ("B", b)):
            key = arm + str(seed)
            folder, row = proof(arm, seed, draws)
            artifacts[key] = row
            if locked is None:
                scores[key] = paired.read_score(folder / "val_scores.csv", "val")
            else:
                assert locked["proof"][key] == row
                dest = ROOT / "remote/htdt/predictions" / arm / str(seed)
                test = dest / "test_scores.csv"
                info = job.read(dest / "meta.json")
                assert info == dict(
                    arm=arm,
                    seed=seed,
                    checkpoint=row["checkpoint"],
                    val=row["val"],
                    runtime=row["runtime"],
                    test=train.digest(test),
                    mass=export.held.MASS_SHA,
                    source=train.digest(export.__file__),
                )
                row["test"] = info["test"]
                scores[key] = paired.read_score(test, "test")
        assert artifacts[f"A{seed}"]["runtime"] == artifacts[f"B{seed}"]["runtime"]
    return scores, artifacts


def evaluate(scores, dan, locked):
    split = "val" if locked is None else "test"
    ds = p4.evaluation(split, dan=dan)
    family = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(paired.cv.make_folds(ds, family, "family")) if split == "val" else None
    if folds:
        np.testing.assert_array_equal(
            np.sort(np.concatenate([held for _, _, held in folds])), np.arange(len(ds.y))
        )
    slopes, metrics = {}, {}
    for arm in "AB":
        d = np.array([scores[arm + str(s)].loc[ds.ids].to_numpy() for s in range(3)])
        for suffix, raw in zip(("0", "1", "2", "ensemble"), [*d, d.mean(axis=0)], strict=True):
            key = arm + suffix
            x = raw[ds.ib] - raw[ds.ia]
            z, slopes[key] = paired.logits(ds, x, folds, None if locked is None else locked["beta"][key])
            metrics[key] = np.logaddexp(0, z) - ds.y * z
            metrics[key + "_acc"] = ((np.sign(x) + 1) * 0.5 == ds.y).astype(float)
            if split == "test":
                official = ds.evaluate(dict(zip(ds.ids, raw, strict=True)), beta=slopes[key])
                np.testing.assert_allclose(
                    official["nll"], np.average(metrics[key], weights=ds.weight), atol=1e-12, rtol=0
                )
        for suffix in ("", "_acc"):
            metrics[arm + suffix] = np.mean([metrics[arm + str(s) + suffix] for s in range(3)], axis=0)
    result = dict(beta=slopes)
    masks = {"all": np.ones(len(ds.y), bool)}
    if dan:
        masks["near"] = paired.target.near_threshold(ds)
    for name, mask in masks.items():
        keys = ["", "_acc", "ensemble", "ensemble_acc"]
        pairs = [("B" + k, "A" + k) for k in keys]
        item = paired.ev.paired(ds, family, mask, metrics, pairs, 5000)
        result[name] = item
        for suffix in ("", "_acc"):
            deltas = [
                item["metrics"]["B" + str(s) + suffix] - item["metrics"]["A" + str(s) + suffix]
                for s in range(3)
            ]
            contrast = item["contrasts"]["B" + suffix + "-A" + suffix]
            np.testing.assert_allclose(np.mean(deltas), contrast["delta"], atol=1e-12, rtol=0)
            contrast["by_seed"] = deltas
        print(split, dan, name, item["metrics"]["A"], item["metrics"]["B"], item["contrasts"]["B-A"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", metavar="VALIDATION_SHA256")
    opt = parser.parse_args()
    os.umask(0o077)
    locked = None
    if opt.test:
        assert train.digest(VAL) == opt.test
        locked = job.read(VAL)
        assert locked["source"] == train.digest(__file__)
    scores, artifacts = collect(locked)
    out = dict(proof=artifacts, source=train.digest(__file__), validation=opt.test)
    for mode in ("full", "dan"):
        out[mode] = evaluate(scores, mode == "dan", None if locked is None else locked[mode])
    target = ROOT / "evaluation.json" if locked else VAL
    train.dump(target, out)
    print(target, train.digest(target))


if __name__ == "__main__":
    main()
