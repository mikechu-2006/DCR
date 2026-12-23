"""Check whether a monotone, bounded logit can explain the score-gap effect."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_du_summary as du


def saturate(x, a, b):
    return a*x/(1 + b*np.abs(x))


def fit(diff, y, weight, *, beta=1., penalty=None):
    """Regularized fit uses only two bounded coefficients. Chart scores are immutable."""
    w = weight / weight.sum()
    constrained = penalty is not None
    if constrained and (penalty <= 0 or not np.isfinite(penalty) or beta <= 0 or not np.isfinite(beta)):
        raise ValueError("Expected a positive penalty and reference slope")
    x = diff * beta
    cap = 1/8 if constrained else 0.
    ridge = penalty if constrained else 0.

    def objective(theta):
        log_a, extra = theta
        a = np.exp(log_a)
        b = extra + cap*a
        z = saturate(x, a, b)
        slope = w * (expit(z) - y) * z
        db = -slope @ (np.abs(x)/(1 + b*np.abs(x)))
        loss = w @ (np.logaddexp(0., z)-y*z) + .5*ridge*(theta @ theta)
        return loss, np.array([slope.sum() + cap*a*db, db]) + ridge*theta

    bounds = [(-np.log(2), np.log(2)), (0., 1.)] if constrained else [(-12., 12.), (0., None)]
    opt = minimize(objective, [.4, .25], method="L-BFGS-B", jac=True, bounds=bounds,
                   options={"gtol": 1e-8, "ftol": 1e-13, "maxls": 60})
    grad = opt.jac.copy()
    for i, (lo, hi) in enumerate(bounds):
        if (opt.x[i] == lo and grad[i] > 0) or (opt.x[i] == hi and grad[i] < 0):
            grad[i] = 0
    if not np.isfinite(opt.fun) or not np.max(np.abs(grad)) < 1e-6:
        raise ValueError((opt.message, opt.x, grad))
    a = float(np.exp(opt.x[0]))
    return beta*a, beta*(float(opt.x[1]) + cap*a)


def estimate(cv, raw, split, penalty=None, *, fixed=False):
    ds = cv.val
    diff = raw[ds.ib]-raw[ds.ia]
    logs = {k: np.full_like(diff, np.nan) for k in ("bt", "sat")}
    params = []
    for _, train, ev in cv.folds[split]:
        if not len(ev):
            continue
        if np.isfinite(logs["bt"][ev]).any():
            raise ValueError("Overlapping evaluation pairs")
        args = (diff[train], ds.y[train], ds.weight[train])
        beta = du.fit_slope(*args)
        if fixed:
            # The exact center of the L2 prior, with zero additional fitted parameters.
            a, b = beta, beta/8
        else:
            a, b = fit(*args, beta=1. if penalty is None else beta, penalty=penalty)
        if (fixed or penalty is not None) and a/b > 8+1e-10:
            raise ValueError("Unbounded calibration")
        logs["bt"][ev] = beta * diff[ev]
        logs["sat"][ev] = saturate(diff[ev], a, b)
        params.append([beta, a, b])
    if not all(np.isfinite(z).all() and np.array_equal(np.sign(z), np.sign(diff)) for z in logs.values()):
        raise ValueError("Changed order or missing validation predictions")
    losses = {k: np.logaddexp(0., z) - ds.y*z for k, z in logs.items()}
    bins = []
    edge = [0., .5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., np.inf]
    for left, right in zip(edge[:-1], edge[1:], strict=True):
        use = (np.abs(diff) >= left) & (np.abs(diff) < right)
        if not use.any():
            continue
        w = ds.weight[use]
        observed = np.where(diff[use] > 0, ds.y[use], 1-ds.y[use])
        observed = np.where(diff[use] == 0, .5, observed)
        row = dict(left=left, right=right if np.isfinite(right) else None, pairs=int(use.sum()),
                   mass=float(w.sum()/ds.weight.sum()), correct=float(np.average(observed, weights=w)))
        for key, z in logs.items():
            row[key] = float(np.average(expit(np.abs(z[use])), weights=w))
        bins.append(row)
    return losses, bins, params


def report(cv, fields):
    ds = cv.val
    delta = fields["sat"]-fields["bt"]
    ci = du.study.account_intervals(ds.account, ds.weight, fields, [("sat", "bt")], du.study.DRAWS)
    loo = du.study.leave_family(cv.family[ds.ia], cv.family[ds.ib], ds.weight, fields, [("sat", "bt")])
    return dict(nll={k: float(np.average(v, weights=ds.weight)) for k,v in fields.items()},
                delta=float(np.average(delta, weights=ds.weight)), account95=ci["sat-bt"],
                leave_family=loo["sat-bt"], duration=du.ext.averages(cv, delta)[1])


def main():
    cv = du.CalibrationCV()
    out = du.ROOT / "readout"
    primary = du.ext.read(out / "du.json")
    results = {}
    for arm in du.ARMS:
        if primary["missing"][arm]:
            continue
        result = results[arm] = {}
        root = du.ROOT / "extension/50" if arm == "HA" else out / arm
        raw = []
        for seed in du.ext.SEEDS:
            folder = root / str(seed)
            file = folder / "val_scores.csv"
            if du.ext.sha(file) != du.ext.read(folder / "result.json")["files"][file.name]:
                raise ValueError("Validation file changed")
            raw.append(cv.read_scores(file))
        for split in ("family", "account"):
            members = [estimate(cv, x, split) for x in raw]
            avg = {k: np.mean([row[0][k] for row in members], axis=0) for k in members[0][0]}
            item = result[split] = report(cv, avg)
            logits, bins, params = estimate(cv, np.mean(raw, axis=0), split)
            item.update(ensemble=report(cv, logits), bins_ensemble=bins, params_ensemble=params,
                        by_seed=[report(cv, row[0]) for row in members])
            if split == "family":
                for z, key in [(item, "score"), (item["ensemble"], "raw_mean")]:
                    np.testing.assert_allclose(z["nll"]["bt"], primary["models"][arm][key]["nll"],
                                               atol=1e-12, rtol=0)
            print(arm, split, item["nll"], item["account95"], item["ensemble"]["nll"], flush=True)
            if arm == "HA":
                item["regularized"] = {}
                for penalty in (.01, .1, None):
                    fixed = penalty is None
                    key = "fixed" if fixed else str(penalty)
                    block = [estimate(cv, x, split, penalty, fixed=fixed) for x in raw]
                    avg = {k: np.mean([r[0][k] for r in block], axis=0) for k in block[0][0]}
                    paired = item["regularized"][key] = report(cv, avg)
                    fields, bins, params = estimate(cv, np.mean(raw, axis=0), split, penalty, fixed=fixed)
                    paired.update(ensemble=report(cv, fields), bins_ensemble=bins, params_ensemble=params,
                                  by_seed=[report(cv, r[0]) for r in block], params=[r[2] for r in block])
                    print("bounded", key, split, paired["nll"], paired["account95"],
                          paired["ensemble"]["nll"], flush=True)
    (out / "saturation.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
