"""Exploratory held-out calibration of frozen scores using d, u or log duration."""
import argparse
import json
from pathlib import Path
import sys
from copy import copy

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_du_summary as du


def paired_features(ds, field):
    a, b = field[ds.ia], field[ds.ib]
    return np.column_stack((np.ones(len(a)), .5*(a+b), np.abs(a-b)))


def calibration(cv, d, u):
    ds = cv.val
    diff = d[ds.ib]-d[ds.ia]
    time = du.length_features(cv)
    features = paired_features(ds, d)
    par_d, turning = [], np.zeros(len(diff), bool)
    zd = np.full_like(diff, np.nan)
    for _, fit, ev in cv.folds["family"]:
        par = du.length_params(features[fit], diff[fit], ds.y[fit], ds.weight[fit])
        zd[ev] = diff[ev] * np.exp(features[ev] @ par)
        par_d.append(par.tolist())
        # At fixed mean d, derivative of gap * exp(b*gap) changes sign at -1/b.
        turning[ev] = 1 + par[2]*np.abs(diff[ev]) < 0
    if not np.isfinite(zd).all() or not np.array_equal(np.sign(zd), np.sign(diff)):
        raise ValueError("Invalid score calibration")
    logits = dict(score=du.calibrate(cv, diff),
                  duration=du.calibrate(cv, diff, time),
                  fitted_d=zd,
                  d_mean=du.calibrate(cv, diff, features[:, :2]),
                  d_gap=du.calibrate(cv, diff, features[:, [0, 2]]),
                  d_time=du.calibrate(cv, diff, np.column_stack((features, time[:, 1:]))))
    params = dict(d=par_d, decreasing_mass=float(np.average(turning, weights=ds.weight)))
    if np.any(u):
        add_uncertainty(cv, d, u, diff, features, logits, params)
    else:
        logits["native"] = logits["score"]
    return {k: np.logaddexp(0, z)-ds.y*z for k, z in logits.items()}, params


def add_uncertainty(cv, d, u, diff, features, logits, params):
    ds = cv.val
    # The factor 100 only conditions the solver. Each feature has a free slope.
    x = paired_features(ds, 100*u)
    coeff = []
    zu = np.full_like(diff, np.nan)
    for _, fit, ev in cv.folds["family"]:
        par = du.length_params(x[fit], diff[fit], ds.y[fit], ds.weight[fit])
        coeff.append((par * [1., 100., 100.]).tolist())
        zu[ev] = diff[ev] * np.exp(x[ev] @ par)
    if not np.isfinite(zu).all() or not np.array_equal(np.sign(zu), np.sign(diff)):
        raise ValueError("Unexpected changes to ranking")
    params["u"] = coeff
    logits.update(native=du.calibrate(cv, du.pair_logits(d, u, ds.ia, ds.ib)),
                  u_mean=du.calibrate(cv, diff, x[:, :2]),
                  u_gap=du.calibrate(cv, diff, x[:, [0, 2]]), fitted_u=zu,
                  d_u=du.calibrate(cv, diff, np.column_stack((features, x[:, 1:]))))


def stats(cv, means):
    ds = cv.val
    scores = {k: float(np.average(v, weights=ds.weight)) for k, v in means.items()}
    pairs = [(a, b) for a in ("fitted_u", "fitted_d") if a in means for b in means if a != b]
    pairs.append(("d_time", "fitted_d"))
    if "d_u" in means:
        pairs.append(("d_u", "fitted_d"))
    return dict(nll=scores,
                account95=du.study.account_intervals(ds.account, ds.weight, means, pairs, du.study.DRAWS),
                leave_family=du.study.leave_family(cv.family[ds.ia], cv.family[ds.ib], ds.weight, means, pairs))


def compare(cv, folder, ref):
    ds = cv.val
    members, raw, coefficients = {}, [], {}
    for s in du.ext.SEEDS:
        path = folder / str(s)
        file = path / "val_scores.csv"
        info = du.ext.read(path / "result.json")
        if du.ext.sha(file) != info["files"][file.name]:
            raise ValueError("Wrong validation scores")
        d = cv.read_scores(file)
        u = (pd.read_csv(file, float_precision="round_trip").set_index("beatmap_id").loc[ds.ids, "u"].to_numpy()
             if "U" in folder.name else np.zeros_like(d))
        raw.append(np.stack([d, u]))
        members[s], coefficients[s] = calibration(cv, d, u)
    means = {k: np.mean([v[k] for v in members.values()], axis=0) for k in members[0]}
    item = stats(cv, means)
    pooled, coefficients["ensemble"] = calibration(cv, *np.mean(raw, axis=0))
    item.update(ensemble=stats(cv, pooled), coefficients=coefficients,
                by_seed={s: {k: float(np.average(v, weights=ds.weight)) for k, v in losses.items()}
                         for s, losses in members.items()})
    if ref is not None:
        for k in ("score", "native", "duration"):
            key = "length" if k == "duration" else k
            np.testing.assert_allclose(item["nll"][k], ref[key]["nll"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(item["ensemble"]["nll"]["duration"], ref["raw_length"]["nll"],
                                   atol=1e-12, rtol=0)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=du.ARMS)
    arm = parser.parse_args().arm
    out = du.ROOT / "readout"
    report = du.ext.read(out / "du.json")
    cv = du.CalibrationCV()
    result = {}
    for split in ("family", "account"):
        # Reuse the exact calibration code under the alternative account partition.
        view = copy(cv)
        view.folds = {"family": cv.folds[split]}
        ref = report["models"].get(arm) if split == "family" and not report["missing"][arm] else None
        folder = du.ROOT / "extension/50" if arm == "HA" else out / arm
        item = result[split] = compare(view, folder, ref)
        print(split, arm, item["nll"], item["ensemble"]["nll"], flush=True)
    (out / f"calibration_{arm}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
