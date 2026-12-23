"""Paired A995 comparison of raw, union350 and five120. No test reads before validation lock."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_period_train as run,
    cnn_sv35_period_export as export,
    cnn_sv35_calibration as cv,
    cnn_sv35_nocap_old_target as target,
    cnn_sv35_nocap_eval as ev,
    cnn_sv35_period_plan as planner,
)

p4, job, train, ROOT = cv.p4, run.job, run.train, run.ROOT
ARM_PAIRS = (("B", "A"), ("C", "A"), ("C", "B"))
VAL = ROOT / "validation.json"


def read_score(path, part):
    expected = p4.chart_table().query("split == @part").index.sort_values()
    scores = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    np.testing.assert_array_equal(scores.index, expected)
    assert np.isfinite(scores.score).all()
    if "u" in scores:
        assert scores.u.eq(0).all()
    return scores.score


def verify(arm, seed):
    folder = export.folder(arm, seed)
    src = folder.parent / "warm"
    res = job.read(folder / "result.json")
    warm = job.read(src / "result.json")
    ref = p4.manifest()["plans"][str(seed)]
    cuts = [ref["warm"][0], ref["end"][0]]
    if arm == "A":
        schedule = ref["sha256"]
        views = [ref["warm"][1], ref["end"][1]]
        plan = p4.training_plan(seed)
    else:
        path = ROOT / "plans" / arm / "plans.json"
        meta = job.read(path)
        row = meta["plans"][str(seed)]
        file = path.with_name(f"{seed}.npz")
        assert meta["rule"] == arm and meta["source"] == train.digest(planner.__file__)
        assert meta["filter_source"] == train.digest(planner.filt.__file__)
        assert meta["manifest"] == train.digest(p4.SPLIT_INFO) and row["baseline"] == ref["sha256"]
        assert train.digest(file) == row["sha256"] and row["steps"] == cuts
        schedule, views = row["digest"], row["views"]
        plan = run.exp.schedule.unpack(file)
    assert train.plan_digest(plan) == schedule and len(plan) == cuts[1]
    assert warm["config"]["initial"] == run.pool.INITIAL[seed]
    assert (
        res["config"]["parent"] == warm["files"]["final.pt"]
        and res["config"]["parent_state"] == warm["state"]
    )
    baseline = export.folder("A", seed).parent
    for info, loc, lo, hi, seen in [
        (warm, src, 0, cuts[0], views[0]),
        (res, folder, cuts[0], cuts[1], views[1]),
    ]:
        cfg = info["config"]
        assert job.check(loc, cfg) and cfg["seed"] == seed and cfg["protocol"] == p4.PROTOCOL
        assert cfg["pool_source"] == train.digest(run.pool.__file__) and cfg["manifest"] == train.digest(
            p4.SPLIT_INFO
        )
        assert (
            cfg["objective"] == "bt"
            and cfg["ln_half"]
            and cfg["sigma_ms"] == 0
            and cfg.get("noise_floor", 0) == 0
        )
        assert cfg["offset"] == lo and cfg["steps"] == hi - lo and cfg["schedule"] == schedule
        assert cfg["plan"] == train.plan_digest(plan[lo:hi])
        assert cfg["total_views"] == seen == sum(len(batch[3]) for batch in plan[:hi])
        if arm != "A":
            assert cfg["period_rule"] == arm and cfg["period_manifest"] == train.digest(path)
            assert cfg["train_rows"] == meta["train"] and cfg["period_source"] == train.digest(
                run.__file__
            )
            original = job.read(baseline / loc.name / "result.json")["config"]
            diff = {k for k in original if cfg.get(k) != original[k]}
            assert diff <= {
                "schedule",
                "train_rows",
                "plan",
                "total_views",
                "parent",
                "parent_state",
                "initial",
            }, diff
    return dict(
        checkpoint=res["files"]["final.pt"],
        val=res["files"]["val_scores.csv"],
        schedule=schedule,
        seconds=warm["seconds"] + res["seconds"],
        views=views[1],
        forwards=sum(len(r[0]) for r in plan),
    )


def predictions(arms, locked=None):
    scores, proof = {}, {}
    for arm in arms:
        for seed in range(3):
            k = f"{arm}{seed}"
            proof[k] = verify(arm, seed)
            if locked is None:
                path = export.folder(arm, seed) / "val_scores.csv"
                scores[k] = read_score(path, "val")
            else:
                assert proof[k] == locked["proof"][k]
                path = ROOT / "predictions" / arm / str(seed) / "test_scores.csv"
                meta = job.read(path.with_name("meta.json"))
                expected = dict(
                    arm=arm,
                    seed=seed,
                    source=train.digest(export.__file__),
                    test=train.digest(path),
                    mass=export.MASS_SHA,
                    checkpoint=proof[k]["checkpoint"],
                    val=proof[k]["val"],
                )
                assert expected.items() <= meta.items()
                proof[k]["test"] = meta["test"]
                scores[k] = read_score(path, "test")
    return scores, proof


def logits(ds, x, folds, beta=None):
    if ds.split == "val":
        if beta is not None:
            raise ValueError("Expected validation fits")
        z = np.full(len(x), np.nan)
        for _, fit, held in folds:
            z[held] = x[held] * cv.fit_slope(x[fit], ds.y[fit], ds.weight[fit])
        assert np.isfinite(z).all()
        return z, cv.fit_slope(x, ds.y, ds.weight)
    if ds.split != "test" or beta is None or beta <= 0 or not np.isfinite(beta):
        raise ValueError("Locked validation slope required")
    return x * beta, beta


def evaluate(arms, scores, mode, locked=None):
    dan = mode == "dan"
    ds = p4.evaluation("val" if locked is None else "test", dan=dan)
    family = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = None
    if ds.split == "val":
        folds = list(cv.make_folds(ds, family, "family"))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([h for _, _, h in folds])), np.arange(len(ds.y))
        )
    beta, values = {}, {}
    for key, frame in scores.items():
        d = frame.loc[ds.ids].to_numpy()
        x = d[ds.ib] - d[ds.ia]
        z, beta[key] = logits(ds, x, folds, None if locked is None else locked[mode]["beta"][key])
        values[key] = np.logaddexp(0, z) - ds.y * z
        values[key + "_acc"] = ((np.sign(x) + 1) * 0.5 == ds.y).astype(float)
        if locked is not None:
            test = ds.evaluate(frame.to_dict(), beta=beta[key])
            np.testing.assert_allclose(
                test["nll"], np.average(values[key], weights=ds.weight), atol=1e-12, rtol=0
            )
    masks = dict(all=np.ones(len(ds.y), bool))
    if dan:
        masks["near"] = target.near_threshold(ds)
    summary = dict(beta=beta)
    pairs = [
        (a + suffix, b + suffix)
        for a, b in ARM_PAIRS
        for suffix in ("", "_acc")
        if a in arms and b in arms
    ]
    means = {
        arm + suffix: np.mean([values[arm + str(s) + suffix] for s in range(3)], axis=0)
        for arm in arms
        for suffix in ("", "_acc")
    }
    for name, m in masks.items():
        result = ev.paired(ds, family, m, means, pairs, 2000 if pairs else 0)
        by_seed = {k: float(np.average(v[m], weights=ds.weight[m])) for k, v in values.items()}
        result["by_seed"] = by_seed
        for a, b in pairs:
            v = result["contrasts"][a + "-" + b]
            v["deltas"] = [
                by_seed[a[0] + str(s) + a[1:]] - by_seed[b[0] + str(s) + b[1:]] for s in range(3)
            ]
            np.testing.assert_allclose(np.mean(v["deltas"]), v["delta"], atol=1e-12, rtol=0)
        summary[name] = result
        print(mode, name, result["metrics"], flush=True)
    if locked is None:
        prior = job.read(run.pool.ROOT / "validation.json")["joint"][mode]["models"]["A"]["by_seed"]
        for s in range(3):
            np.testing.assert_allclose(
                summary["all"]["by_seed"][f"A{s}"], prior[str(s)], atol=1e-11, rtol=0
            )
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    opts = cli.add_mutually_exclusive_group()
    opts.add_argument("--baseline-only", action="store_true")
    opts.add_argument("--test", metavar="VALIDATION_SHA256")
    args = cli.parse_args()
    locked = None
    if args.test:
        if train.digest(VAL) != args.test:
            raise ValueError("Validation digest mismatch")
        locked = job.read(VAL)
        assert locked["source"] == train.digest(__file__)
    arms = "A" if args.baseline_only else "ABC"
    scores, proof = predictions(arms, locked)
    out = dict(source=train.digest(__file__), proof=proof, validation=args.test)
    for mode in ("full", "dan"):
        out[mode] = evaluate(arms, scores, mode, locked)
    if not args.baseline_only:
        path = VAL if locked is None else ROOT / "evaluation.json"
        train.dump(path, out)
        print(path, train.digest(path))


if __name__ == "__main__":
    main()
