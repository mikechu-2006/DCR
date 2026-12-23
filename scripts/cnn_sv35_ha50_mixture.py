"""Frozen HA50 ensemble, SV35 validation only. Compare four links on the same folds.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B scripts/cnn_sv35_ha50_mixture.py
"""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_du_saturation as sat

du = sat.du
RIDGE = .001
SPEC = {
    "noise": dict(keys=["k", "epsilon"], start=[1.35, .05], center=[1., 0.],
                  bounds=[(.5, 3.), (0., .3)]),
    "mix": dict(keys=["fast", "slow", "pi"], start=[1.5, .2, .8], center=[1., 1., .5],
                bounds=[(1., 3.), (.05, 1.), (.05, .95)]),
}


def reverse(arm, gap, theta):
    """Reverse-direction probability as a function of |x|, with exact derivatives."""
    fast = expit(-theta[0]*gap)
    df = -gap*fast*(1-fast)
    if arm == "noise":
        eps = theta[1]
        return eps/2 + (1-eps)*fast, ((1-eps)*df, .5-fast)
    if arm != "mix":
        raise ValueError(arm)
    slow = expit(-theta[1]*gap)
    pi = theta[2]
    return pi*fast + (1-pi)*slow, (pi*df, -(1-pi)*gap*slow*(1-slow), fast-slow)


def nll(p, y):
    # Compute tails directly, avoiding 1-sigmoid(x) at large x.
    return -y*np.log(p) - (1-y)*np.log1p(-p)


def objective(theta, arm, gap, reverse_y, w):
    p, jac = reverse(arm, gap, theta)
    grad = w*(p-reverse_y)/(p*(1-p))
    diff = theta - SPEC[arm]["center"]
    return (w @ nll(p, reverse_y) + .5*RIDGE*(diff @ diff),
            np.array([grad @ col for col in jac]) + RIDGE*diff)


def fit(arm, gap, reverse_y, weight):
    spec = SPEC[arm]
    result = minimize(objective, spec["start"], args=(arm, gap, reverse_y, weight/weight.sum()),
                      method="L-BFGS-B", jac=True, bounds=spec["bounds"],
                      options={"gtol": 1e-9, "ftol": 1e-14, "maxls": 60})
    lo, hi = np.array(spec["bounds"]).T
    projected = result.x - np.clip(result.x - result.jac, lo, hi)
    if not np.isfinite(result.fun) or not np.max(np.abs(projected)) < 1e-6:
        raise ValueError((result.message, result.x, projected))
    return result.x


def compare(cv, d):
    ds = cv.val
    if ds.split != "val":
        raise ValueError("Validation only")
    losses, _, fits = sat.estimate(cv, d, "family", penalty=.01)
    diff = d[ds.ib] - d[ds.ia]
    reverse_y = np.where(diff >= 0, 1-ds.y, ds.y)
    losses.update({arm: np.full(len(diff), np.nan) for arm in SPEC})
    params = []
    folds = (f for f in cv.folds["family"] if len(f[2]))
    for (key, train, ev), (beta, a, b) in zip(folds, fits, strict=True):
        gap = np.abs(beta*diff)
        row = dict(fold=key, beta=beta, train_pairs=len(train), held_pairs=len(ev),
                   sat=dict(a=a/beta, c=(b-a/8)/beta))
        for arm, spec in SPEC.items():
            theta = fit(arm, gap[train], reverse_y[train], ds.weight[train])
            row[arm] = dict(zip(spec["keys"], theta.tolist(), strict=True))
            p, _ = reverse(arm, gap[ev], theta)
            if not np.array_equal(np.sign(.5-p), np.sign(gap[ev])):
                raise ValueError("Changed pair ordering")
            losses[arm][ev] = nll(p, reverse_y[ev])
        params.append(row)
    if not all(np.isfinite(v).all() for v in losses.values()):
        raise ValueError("Nonfinite or missing held-out predictions")
    return losses, params


def report(cv, losses):
    ds = cv.val
    pairs = [(b, a) for a, b in combinations(losses, 2)]
    intervals = du.study.account_intervals(ds.account, ds.weight, losses, pairs, du.study.DRAWS)
    leave = du.study.leave_family(cv.family[ds.ia], cv.family[ds.ib], ds.weight, losses, pairs)
    delta = {}
    for i, j in pairs:
        k = f"{i}-{j}"
        value, cells = du.ext.averages(cv, losses[i]-losses[j])
        delta[k] = dict(delta=value, account95=intervals[k], duration=cells, leave_family=leave[k])
    return dict(nll={k: np.average(v, weights=ds.weight) for k, v in losses.items()}, contrasts=delta)


def main():
    cv = du.CalibrationCV()
    if len(cv.val.y) != 117450:
        raise ValueError("Expected the full SV35 validation population")
    members, hashes = [], {}
    for seed in (0, 1, 2):
        folder = du.ROOT / "extension/50" / str(seed)
        f = folder / "val_scores.csv"
        record = du.ext.read(folder / "result.json")
        du.ext.require(record["config"], folder, seed=seed, code="HA", target=50,
                       arm="H60", protocol=du.p4.PROTOCOL, objective="bt", jitter=True,
                       random_mirror=True, sv=False, scale=.4, od_input="head")
        hashes[seed] = du.ext.sha(f)
        if hashes[seed] != record["files"][f.name]:
            raise ValueError("Validation scores changed")
        members.append(cv.read_scores(f))
    raw = np.mean(members, axis=0)
    raw.flags.writeable = False
    losses, params = compare(cv, raw)
    result = report(cv, losses)
    np.testing.assert_allclose([result["nll"][k] for k in ("bt", "sat")],
                               [.49890493467916525, .4910692413093681], atol=1e-11, rtol=0.)
    result.update(protocol=du.p4.PROTOCOL, split="val", pairs=len(cv.val.y), weights="record",
                  model="HA50 raw mean d, seeds 0/1/2", score_sha256=hashes, folds=params,
                  family_seed=cv.fold_seed, draws=du.study.DRAWS, ridge=RIDGE, spec=SPEC,
                  sat=dict(cap=8, penalty=.01))
    out = du.ROOT / "readout/ha50_link/mixture_val.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(out, result["nll"])
    for k, row in result["contrasts"].items():
        print(k, row["delta"], row["account95"], row["duration"])
    for arm, spec in SPEC.items():
        for key in spec["keys"]:
            print(arm, key, np.quantile([r[arm][key] for r in params], [0., .5, 1.]))


if __name__ == "__main__":
    main()
