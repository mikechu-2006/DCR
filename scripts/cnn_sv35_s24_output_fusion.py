"""Frozen S24 outputs only. Compare fixed and learned linear maps on validation."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_eval as ev

ROOT = ev.p4.RUN_DIR / "gap_order/S24/to90"
MEAN = np.kron(np.eye(2), np.ones((1, 3)) / 3)
ARMS = ("convex", "separate", "dense")


def read(ds, frames):
    data = []
    for i in range(3):
        path = ROOT / str(i) / "val_scores.csv"
        ref = json.loads((path.parent / "result.json").read_text())
        assert ref["config"]["seed"] == i and ref["config"]["parameters"] == 578373
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["files"][path.name]
        data.append(ev.read_scores(path, ds, frames))
    # Rows are d0,d1,d2,u0,u1,u2. Never join two charts before scoring.
    return np.stack(data, axis=1).reshape(6, -1)


def losses(scores, a, b, y, eps):
    """Return Bernoulli losses and intermediate quantities for differentiation."""
    d, u = scores
    v = np.exp(2 * u)
    scale = np.sqrt((v[a] + v[b]) / 2)
    z = (d[b] - d[a]) / scale
    s = expit(z)
    p = eps + (1 - 2 * eps) * s
    q = eps + (1 - 2 * eps) * expit(-z)
    return -(y * np.log(p) + (1 - y) * np.log(q)), (p, q, s, z, scale, v)


def objective(theta, idx, features, a, b, y, weight):
    matrix = np.zeros_like(MEAN)
    matrix.ravel()[idx] = theta[:-1]
    eps = theta[-1]
    loss, (p, q, s, z, scale, v) = losses(matrix @ features, a, b, y, eps)
    grad_p = weight * ((1 - y) / q - y / p)
    grad_z = grad_p * (1 - 2 * eps) * s * expit(-z)
    n = len(v)
    gd = np.bincount(b, grad_z / scale, n) - np.bincount(a, grad_z / scale, n)
    common = -grad_z * z / (v[a] + v[b])
    gu = v * (np.bincount(a, common, n) + np.bincount(b, common, n))
    grad = np.stack([gd, gu]) @ features.T
    return loss @ weight, np.r_[grad.ravel()[idx], grad_p @ (1 - 2 * s)]


def fit(arm, ds, x, ca, start):
    # d contains beta. d bias cancels, u bias can be absorbed in beta.
    idx = np.arange(12) if arm == "dense" else np.flatnonzero(MEAN)
    a, b = ds.ia[ca], ds.ib[ca]
    charts = np.union1d(a, b)
    centered = x - x[:, charts].mean(1, keepdims=True)
    w = ds.weight[ca]
    theta = np.r_[start[0].ravel()[idx], start[1]]
    args = (idx, centered, a, b, ds.y[ca], w / w.sum())
    bounds = [(None, None)] * len(idx) + [(0.0, 0.25)]
    constraints = []
    if arm == "convex":
        bounds = [(0.0, 5.0)] * 3 + [(0.0, 1.0)] * 3 + [(0.0, 0.25)]
        constraints = [
            dict(type="eq", fun=lambda t: t[3:6].sum() - 1),
            dict(
                type="ineq",
                fun=lambda t: np.array([t[:3].sum() - 0.05, 5 - t[:3].sum()]),
            ),
        ]
    res = minimize(
        objective,
        theta,
        jac=True,
        args=args,
        method="SLSQP",
        constraints=constraints,
        bounds=bounds,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    assert res.success and res.fun <= objective(theta, *args)[0] + 1e-10, res.message
    matrix = np.zeros_like(MEAN)
    matrix.ravel()[idx] = res.x[:-1]
    return matrix, res.x[-1], centered, res.fun


def evaluate(dan, frames):
    ds = ev.p4.evaluation("val", dan=dan)
    x = read(ds, frames)
    family = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(ev.link.cv.make_folds(ds, family, "family"))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([f[2] for f in folds])), np.arange(len(ds.y))
    )
    ev.KINDS = ("floor",)
    baseline, params = ev.crossfit(ds, folds, *(MEAN @ x))
    nll, acc = {"mean": baseline["floor"]}, {"mean": baseline["acc"]}
    for i in range(3):
        val, _ = ev.crossfit(ds, folds, x[i], x[3 + i])
        nll[str(i)], acc[str(i)] = val["floor"], val["acc"]
    fits = {}
    for arm in ARMS:
        nll[arm], acc[arm] = np.full(len(ds.y), np.nan), np.full(len(ds.y), np.nan)
        fits[arm] = {}
        for k, ca, te in folds:
            beta, eps, _ = params["floor"][k]
            start = (np.diag([beta, 1]) @ MEAN, eps)
            matrix, eps, centered, fit_nll = fit(arm, ds, x, ca, start)
            base_fit = losses(start[0] @ x, ds.ia[ca], ds.ib[ca], ds.y[ca], start[1])[0]
            fit_diff = fit_nll - np.average(base_fit, weights=ds.weight[ca])
            assert fit_diff < 1e-8
            scores = matrix @ centered
            a, b = ds.ia[te], ds.ib[te]
            nll[arm][te] = losses(scores, a, b, ds.y[te], eps)[0]
            acc[arm][te] = (1 + np.sign(scores[0, b] - scores[0, a])) / 2 == ds.y[te]
            fits[arm][k] = dict(
                matrix=matrix.tolist(),
                eps=eps,
                fit_delta=fit_diff,
                eval_mass=float(ds.weight[te].sum()),
            )
    results = dict(pairs=len(ds.y), fits=fits)
    for name, values in [("nll", nll), ("acc", acc)]:
        assert np.isfinite(list(values.values())).all()
        results[name] = {
            k: float(np.average(v, weights=ds.weight)) for k, v in values.items()
        }
        results[name + "_ci"] = ev.length.account_intervals(
            ds.account, ds.weight, values, [(k, "mean") for k in ARMS], 2000
        )
        print(
            "dan" if dan else "full",
            name,
            results[name],
            results[name + "_ci"],
            flush=True,
        )
    assert round(results["nll"]["mean"], 6) == (0.349358 if dan else 0.486315)
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        frames = ev.p4.ChartCache().frames
        report = {key: evaluate(key == "dan", frames) for key in ("full", "dan")}
    (ROOT / "s24_fusion_val.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
