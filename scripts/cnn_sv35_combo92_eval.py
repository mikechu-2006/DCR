"""Evaluate frozen Combo92 and Pool30 A/1 endpoints. Fit only on validation."""

import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_combo92_data as data, cnn_sv35_combo92_export as export
from scripts import cnn_sv35_calibration as cv, cnn_sv35_nocap_old_target as target

p4, run, job, train = data.p4, export.run, export.job, data.train
FLOORS = {"old": 0.0, **run.ARMS, "Gentle": 0.0}
CONTRASTS = (("BT", "old"), ("N015", "BT"), ("N015", "old"), ("Gentle", "BT"), ("Gentle", "old"))


def combo_validation(dan):
    rows, edges = data.load("val")
    if dan:
        edges = edges[edges.dan]
    ids = sorted(map(int, rows.beatmap_id.unique()))
    ix = rows.beatmap_id.map({k: i for i, k in enumerate(ids)}).to_numpy()
    i, j = edges.ia.to_numpy(), edges.ib.to_numpy()
    return SimpleNamespace(
        split="val",
        ids=ids,
        ia=ix[i],
        ib=ix[j],
        y=edges.y.to_numpy(float),
        weight=edges.weight.to_numpy(float),
        account=pd.factorize(rows.player_id_base.to_numpy()[i])[0],
    )


def values(frame, ds):
    d = frame.loc[ds.ids].to_numpy(float)
    assert np.isfinite(d).all()
    return d[ds.ib] - d[ds.ia]


def losses(gap, y, beta, floor):
    z = beta * gap
    if floor == 0:
        return np.logaddexp(0, z) - y * z
    return -(
        y * np.log(floor + (1 - 2 * floor) * expit(z)) + (1 - y) * np.log(floor + (1 - 2 * floor) * expit(-z))
    )


def fit(gap, y, w, floor):
    if floor == 0:
        return cv.fit_slope(gap, y, w)

    def objective(b):
        return np.average(losses(gap, y, np.exp(b), floor), weights=w)

    # Check the global log-scale range before local refinement of the nonconvex link.
    grid = np.linspace(np.log(1e-6), np.log(1e3), 28)
    scores = np.array([objective(g) for g in grid])
    i = int(scores.argmin())
    result = minimize_scalar(
        objective,
        bounds=(grid[max(0, i - 1)], grid[min(i + 1, len(grid) - 1)]),
        method="bounded",
        options=dict(xatol=1e-10),
    )
    assert result.success and result.fun <= scores.min() + 1e-10
    return float(np.exp(result.x))


def calibrate(ds, scores):
    if ds.split != "val":
        raise ValueError("Cannot calibrate outside validation")
    families = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(cv.make_folds(ds, families, "family"))
    assert np.all(np.bincount(np.concatenate([b for _, a, b in folds])) == 1)
    result = {}
    for arm, frame in scores.items():
        x = values(frame, ds)
        y, w = ds.y, ds.weight
        floor = FLOORS[arm]
        b = np.empty_like(x)
        for _, a, ev in folds:
            b[ev] = fit(x[a], y[a], w[a], floor)
        result[arm] = dict(
            oof_nll=float(np.average(losses(x, y, b, floor), weights=w)),
            accuracy=float(np.average((1 + np.sign(x)) / 2 == y, weights=w)),
            beta=fit(x, y, w, floor),
            beta_other_link=fit(x, y, w, 0.015 - floor),
        )
    return dict(pairs=len(ds.y), models=result)


def predictions(arms, part):
    scores, proof = {}, {}
    ref = job.read(data.PLAN / "plans.json")
    assert ref["manifest"] == train.digest(data.MANIFEST)
    for arm in arms:
        folder = export.folder(arm)
        result = job.read(folder / "result.json")
        cfg = result["config"]
        before = job.read(folder.parent / "warm/result.json")
        assert job.check(folder, cfg) and job.check(folder.parent / "warm", before["config"])
        assert (
            cfg["parent"] == before["files"]["final.pt"]
            and before["config"]["initial"] == run.pool.INITIAL[1]
        )
        assert (
            cfg["seed"] == 1
            and cfg["ln_half"]
            and cfg["sigma_ms"] == 0
            and cfg["power"] == 2
            and cfg["scale"] == 0.4
        )
        assert cfg["offset"] == 1767 and cfg["steps"] == 3547 and cfg.get("noise_floor", 0.0) == FLOORS[arm]
        assert cfg["pool_source"] == train.digest(run.pool.__file__)
        if arm != "old":
            plan = ref
            if arm == "Gentle":
                plan = job.read(data.ROOT / "gentle_plan/plans.json")
                assert plan["manifest"] == ref["manifest"] and cfg["gap_policy"] == "gentle"
                assert cfg["sampling_source"] == train.digest(
                    Path(__file__).with_name("cnn_sv35_combo92_gap.py")
                )
                assert cfg["gentle_source"] == train.digest(
                    Path(__file__).with_name("cnn_sv35_combo92_gentle.py")
                )
            assert cfg["protocol"] == data.PROTOCOL and cfg["schedule"] == plan["plans"]["1"]["digest"]
            assert cfg["combo_source"] == train.digest(run.__file__) and cfg["manifest"] == ref["manifest"]
        else:
            assert cfg["protocol"] == p4.PROTOCOL
        if part == "test":
            path = data.ROOT / "predictions" / arm
            meta = job.read(path / "meta.json")
            assert meta["source"] == train.digest(export.__file__) and meta["mass"] == export.MASS_SHA
            assert (
                meta["checkpoint"] == result["files"]["final.pt"]
                and meta["val"] == result["files"]["val_scores.csv"]
            )
            src = path / "test_scores.csv"
            assert meta["test"] == train.digest(src)
        else:
            src = folder / "val_scores.csv"
        frame = pd.read_csv(src, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
        np.testing.assert_array_equal(frame.index, p4.chart_table().query("split==@part").index.sort_values())
        scores[arm] = frame.score
        proof[arm] = dict(
            checkpoint=result["files"]["final.pt"],
            score=train.digest(src),
            views=cfg["total_views"],
            seconds=before["seconds"] + result["seconds"],
        )
    return scores, proof


def paired(ds, mask, metrics, contrasts):
    w = ds.weight[mask]
    group = np.unique(ds.account[mask], return_inverse=True)[1]
    totals = np.bincount(group, weights=w)
    rng = np.random.default_rng(20261220)
    indices = rng.integers(len(totals), size=(2000, len(totals)), dtype=np.int32)
    denom = totals[indices].sum(1)
    result = {}
    for lhs, rhs in contrasts:
        key = lhs + "-" + rhs
        row = result[key] = {}
        for metric in ("nll", "accuracy"):
            v = metrics[lhs][metric][mask] - metrics[rhs][metric][mask]
            sums = np.bincount(group, weights=w * v)
            samples = sums[indices].sum(1) / denom
            row[metric] = dict(
                delta=float(sums.sum() / totals.sum()), ci95=np.percentile(samples, [2.5, 97.5]).tolist()
            )
    return result


def summarize(ds, mask, metrics, contrasts):
    w = ds.weight[mask]
    return dict(
        pairs=int(mask.sum()),
        models={
            name: {k: float(np.average(v[mask], weights=w)) for k, v in fields.items()}
            for name, fields in metrics.items()
        },
        contrasts=paired(ds, mask, metrics, contrasts),
    )


def evaluate(ds, frames, calibration, dan):
    assert ds.split == "test"
    metrics = {}
    for arm, frame in frames.items():
        x = values(frame, ds)
        accuracy = ((1 + np.sign(x)) / 2 == ds.y).astype(float)
        for src, info in calibration.items():
            model = info["models"][arm]
            for other in (False, True):
                if other and (src != "a995" or arm not in ("BT", "N015")):
                    continue
                floor = 0.015 - FLOORS[arm] if other else FLOORS[arm]
                beta = model["beta_other_link" if other else "beta"]
                name = src + "_" + arm + ("_swap" if other else "")
                metrics[name] = dict(nll=losses(x, ds.y, beta, floor), accuracy=accuracy)
                if floor == 0:
                    check = ds.evaluate(frame.to_dict(), beta=beta)
                    np.testing.assert_allclose(
                        np.average(metrics[name]["nll"], weights=ds.weight), check["nll"], rtol=1e-12
                    )
    contrasts = [(k + "_" + a, k + "_" + b) for k in calibration for a, b in CONTRASTS]
    contrasts.extend(
        [
            ("combo_BT", "a995_old"),
            ("combo_N015", "a995_old"),
            ("combo_Gentle", "a995_old"),
            ("a995_N015_swap", "a995_BT"),
            ("a995_BT_swap", "a995_BT"),
            ("a995_N015", "a995_BT_swap"),
            ("a995_N015", "a995_N015_swap"),
        ]
    )
    result = dict(all=summarize(ds, np.ones(len(ds.y), bool), metrics, contrasts))
    if dan:
        result["near"] = summarize(ds, target.near_threshold(ds), metrics, contrasts[: len(CONTRASTS)])
    return result


def main(smoke):
    arms = ["old"] if smoke else list(FLOORS)
    val, proof = predictions(arms, "val")
    out = dict(validation={}, val_proof=proof)
    baseline = job.read(run.pool.ROOT / "validation.json")["joint"]
    for mode in ("full", "dan"):
        is_dan = mode == "dan"
        cal = out["validation"][mode] = dict(
            a995=calibrate(p4.evaluation("val", dan=is_dan), val),
            combo=calibrate(combo_validation(is_dan), val),
        )
        np.testing.assert_allclose(
            cal["a995"]["models"]["old"]["oof_nll"],
            baseline[mode]["models"]["A"]["by_seed"]["1"],
            atol=1e-10,
            rtol=0,
        )
        print(mode, cal, flush=True)
    if smoke:
        return
    train.dump(data.ROOT / "calibration.json", out)
    test, out["test_proof"] = predictions(arms, "test")
    out["test"] = {}
    for mode in ("full", "dan"):
        dan = mode == "dan"
        ds = p4.evaluation("test", dan=dan)
        result = out["test"][mode] = evaluate(ds, test, out["validation"][mode], dan)
        print(mode, result["all"]["models"], flush=True)
    train.dump(data.ROOT / "evaluation.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-val-only", action="store_true")
    main(parser.parse_args().baseline_val_only)
