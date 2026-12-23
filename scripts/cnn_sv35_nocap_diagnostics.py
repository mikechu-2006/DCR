"""Post-hoc checks: high-score composition, close pairs, and sensitivity to each u seed."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_ceiling as high, cnn_sv35_nocap_val as cv  # noqa: E402

ev, p4 = high.ev, high.p4
read, sha = ev.ha.ext.read, ev.ha.ext.sha
ROOT = ev.ROOT / "eval" / "".join(ev.ARMS)


def decomposition(ds, scores, params, expected, charts):
    masks, _ = high.partition(ds, charts.notes)
    folds = (cv.family_folds(ds, charts.loc[ds.ids, "beatmapset_id"].to_numpy()) if ds.split == "val"
             else [(None, None, slice(None))])
    near = np.abs(ev.oriented(ds, scores["O"]["ensemble"])) < 1.
    groups = {k: masks[k] for k in high.BINS}
    groups.update({k+"_near": m & near for k, m in list(groups.items())})
    out = {k: dict(share=float(ds.weight[m].sum()/ds.weight.sum()), nll={}) for k, m in groups.items()}
    for arm, rows in scores.items():
        x = ev.oriented(ds, rows["ensemble"])
        loss = np.full(len(ds.y), np.nan)
        for name, _, take in folds:
            fit = params[arm]["ensemble"]
            z = ev.predict(x[take], fit[name] if name else fit)["sat"]
            loss[take] = np.logaddexp(0., z)-ds.y[take]*z
        for k, use in groups.items():
            out[k]["nll"][arm] = float(np.average(loss[use], weights=ds.weight[use]))
        actual = sum(out[k]["share"]*out[k]["nll"][arm] for k in high.BINS)
        np.testing.assert_allclose(actual, expected[arm], rtol=0, atol=1e-12)
    return out


def leave_seed(scores):
    """Hold d fixed within each subset, compare its own u with zero."""
    for arm in ev.SCALED:
        for size in (2, 3):
            for keys in combinations(ev.SEEDS, size):
                d, u = np.mean([scores[arm][k] for k in keys], axis=0)
                yield arm+"".join(keys), (d, u), (d, np.zeros_like(u))


def main():
    val = read(ev.ROOT / "val_oof.json")
    fit = read(ROOT / "val_fit.json")
    tests = read(ROOT / "heldout.json")
    if tests["val_sha256"] != sha(ROOT / "val_fit.json"):
        raise ValueError("Stale held-out results")
    frames, charts = p4.ChartCache().frames, p4.chart_table()
    ds = p4.evaluation("val")
    scores, files = ev.load_scores(ds, frames, ev.ARMS)
    if files != val["hashes"] or files != fit["calibration"]["new"]["full"]["files"]:
        raise ValueError("Different validation endpoints")
    baseline = {a: r["ensemble"]["all"]["sat"] for a, r in val["models"].items()}
    result = dict(val=decomposition(ds, scores, val["parameters"], baseline, charts))
    frozen = {k: [ev.fit_links(ev.oriented(ds, z), ds.y, ds.weight) for z in (scaled, plain)]
              for k, scaled, plain in leave_seed(scores)}
    ev.write(ROOT / "seed_val_fit.json", frozen)
    frozen = read(ROOT / "seed_val_fit.json")
    result.update(heldout_sha256=sha(ROOT / "heldout.json"), oof_sha256=sha(ev.ROOT / "val_oof.json"),
                  seed_val_sha256=sha(ROOT / "seed_val_fit.json"), u_delta={})
    for target, api in (("new", p4), ("old", p4.capped)):
        ds = api.evaluation("test")
        scores, files = ev.load_scores(ds, frames, ev.ARMS)
        report = tests["tests"][target]["full"]
        if report["files"] != files:
            raise ValueError("Different test endpoints")
        row = report["calibrated"]["new"]["ensemble"]["all"]
        if target == "new":
            expected = {a: row["metrics"][a+".sat"] for a in scores}
            params = fit["calibration"]["new"]["full"]["parameters"]
            result["test"] = decomposition(ds, scores, params, expected, charts)
        effects = result["u_delta"][target] = {}
        for key, scaled, plain in leave_seed(scores):
            costs = []
            for z, model in zip((scaled, plain), frozen[key], strict=True):
                pred = ev.predict(ev.oriented(ds, z), model)["sat"]
                costs.append(np.average(np.logaddexp(0., pred)-ds.y*pred, weights=ds.weight))
            effects[key] = float(costs[0]-costs[1])
            if len(key) == 4:
                a = key[0]
                np.testing.assert_allclose(effects[key], row["contrasts"][f"{a}.sat-{a}d.sat"]["delta"],
                                           rtol=0, atol=1e-12)
    ev.write(ROOT / "diagnostics.json", result)


if __name__ == "__main__":
    main()
