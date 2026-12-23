"""Train-only cross-player chart oracles. Keep each account's periods together."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4
from scripts import cnn_sv35_combo92_data as combo

ROOT = p4.RUN_DIR / "player_oracle"
SEED = 20261220
RD, RU = 0.03, 8.0
K = 5
CUTS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, np.inf]


def read(protocol):
    if protocol == "a995":
        rows = p4.load_records("train")
        groups = rows.groupby("player_id", sort=False).indices
        ij = np.concatenate(
            [
                ix[np.array(np.triu_indices(len(ix), 1))]
                for ix in groups.values()
                if len(ix) > 1
            ],
            axis=1,
        )
        a, b = ij.astype(np.int32)
        del ij
        loss = rows.loss.to_numpy(float)
        w = 2.0 / (
            rows.groupby("player_id").beatmap_id.transform("size").to_numpy()[a] - 1
        )
        y = ((1 + np.sign(loss[b] - loss[a])) * 0.5).astype(np.float32)
        meta = p4.manifest()["coverage"]["train"]
        assert len(w) == meta["pairs"] and np.isclose(
            w.sum(), meta["comparable_records"]
        )
    else:
        assert protocol == "combo92"
        rows, pairs = combo.load("train")
        a, b, w, y = (pairs[k].to_numpy() for k in ("ia", "ib", "weight", "y"))
    chart, ids = pd.factorize(rows.beatmap_id, sort=True)
    user, accounts = pd.factorize(rows.player_id_base, sort=True)
    assert np.array_equal(user[a], user[b])
    user = user.astype(np.int32)
    chart = chart.astype(np.int32)
    # Stable fold membership even when one protocol removes an account.
    fold = (
        pd.util.hash_pandas_object(
            pd.Series(accounts).astype(str), index=False
        ).to_numpy()
        % K
    ).astype(np.int8)
    return chart[a], chart[b], y, w, user[a], fold, len(ids)


@njit
def objective(d, u, a, b, y, w, du):
    v = np.exp(2 * u)
    gd = np.zeros_like(d)
    gu = np.zeros_like(d)
    val = 0.0
    for k in range(len(a)):
        i, j = a[k], b[k]
        h = math.sqrt(2.0 / (v[i] + v[j])) if du else 1.0
        z = (d[j] - d[i]) * h
        t = math.exp(-abs(z))
        p = (1.0 if z >= 0.0 else t) / (1.0 + t)
        val += w[k] * (max(z, 0.0) - y[k] * z + math.log1p(t))
        g = w[k] * (p - y[k])
        gd[i] -= g * h
        gd[j] += g * h
        if du:
            r = g * z / (v[i] + v[j])
            gu[i] -= r * v[i]
            gu[j] -= r * v[j]
    return val, gd, gu


def fit_chart(n, edges, init=None):
    a, b, y, w = edges
    du = init is not None
    mass = np.bincount(a, weights=w, minlength=n) + np.bincount(
        b, weights=w, minlength=n
    )
    sd = np.sqrt(0.15 * mass + RD)
    su = np.sqrt(0.1 * mass + RU)

    def obj(x):
        d = x[:n] / sd
        u = x[n:] / su if du else np.zeros(n)
        val, gd, gu = objective(d, u, a, b, y, w, du)
        val += 0.5 * (RD * (d @ d) + RU * (u @ u))
        g = (gd + RD * d) / sd
        if du:
            g = np.r_[g, (gu + RU * u) / su]
        return val, g

    x = np.r_[sd * init, np.zeros(n)] if du else np.zeros(n)
    res = minimize(
        obj,
        x,
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-11, gtol=1e-5, maxiter=500),
    )
    assert res.success, res.message
    d = res.x[:n] / sd
    u = res.x[n:] / su if du else np.zeros(n)
    return (
        d,
        u,
        dict(
            iterations=res.nit,
            grad=float(abs(res.jac).max()),
            u_sd=float(u.std()),
            max_u=float(abs(u).max()),
        ),
    )


def calibrate(x, y, w, kind):
    # Fit only on calibration accounts. Fold signs to estimate reversal probability.
    def obj(t):
        beta, e, rho = params(t)
        z = beta * x
        den = 1 + rho * z
        v = z / den
        s = expit(-v)
        q = e + (1 - 2 * e) * s
        loss = -w @ (y * np.log(q) + (1 - y) * np.log1p(-q))
        g = w * (q - y) / (q * (1 - q))
        h = -g * (1 - 2 * e) * s * (1 - s)
        grad = [h @ (x / den**2)]
        if kind == "floor":
            grad.append(g @ (1 - 2 * s))
        if kind == "sat":
            grad.append(-h @ (v * v))
        return loss, np.array(grad)

    def params(t):
        return (
            t[0],
            t[1] if kind == "floor" else (0.015 if kind == "fixed" else 0.0),
            t[1] if kind == "sat" else 0.0,
        )

    bounds = [(0.05, 5.0)]
    if kind in ("floor", "sat"):
        bounds.append((0.0, 0.25 if kind == "floor" else 1.0))
    w = w / w.sum()
    res = minimize(
        obj,
        [1.0, 0.01][: len(bounds)],
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(ftol=1e-13, gtol=1e-8, maxls=50),
    )
    assert res.success, res.message
    return tuple(map(float, params(res.x)))


def reversal(x, par):
    beta, e, rho = par
    z = beta * x
    return e + (1 - 2 * e) * expit(-z / (1 + rho * z))


def oriented(d, u, a, b, y):
    z = (d[b] - d[a]) / np.sqrt((np.exp(2 * u[a]) + np.exp(2 * u[b])) / 2)
    return abs(z), np.where(z > 0, 1.0 - y, np.where(z < 0, y, 0.5)).astype(float)


def support(a, b, users, n):
    # Each endpoint gets one vote per distinct base account with an eligible comparison.
    keys = np.union1d(users.astype(np.int64) * n + a, users.astype(np.int64) * n + b)
    return np.bincount(keys % n, minlength=n)


def run(protocol):
    a, b, y, w, user, fold, n = read(protocol)
    ef = fold[user]
    size = len(fold)
    report = dict(
        protocol=protocol,
        accounts=int(np.unique(user).size),
        pairs=len(a),
        rd=RD,
        ru=RU,
        folds=[],
    )
    totals = {}
    bins = {}
    for f in range(K):
        ev = ef == f
        ca = ef == (f + 1) % K
        tr = ~(ev | ca)
        edges = tuple(x[tr] for x in (a, b, y, w))
        sup = support(*edges[:2], user[tr], n)
        level = np.minimum(sup[a], sup[b])
        ca &= level > 0
        ev &= level > 0
        users = user[ev]
        weight = w[ev]
        strong = level[ev] >= 30
        info = dict(
            fold=f, fit=int(tr.sum()), cal=int(ca.sum()), eval=int(ev.sum()), models={}
        )
        report["folds"].append(info)
        for label, mask in (("all", np.ones(len(weight), bool)), ("dense", strong)):
            totals.setdefault(label, {}).setdefault("weight", np.zeros(size))[:] += (
                np.bincount(users[mask], weights=weight[mask], minlength=size)
            )
        init = None
        for base in ("d", "du"):
            d, u, diag = fit_chart(n, edges, init)
            init = d
            print(protocol, f, base, diag, flush=True)
            cx, cy = oriented(d, u, a[ca], b[ca], y[ca])
            x, yy = oriented(d, u, a[ev], b[ev], y[ev])
            ix = np.searchsorted(CUTS, x, side="right") - 1
            preds = {}
            for kind in ("bt", "fixed", "floor", "sat"):
                key = base + "_" + kind
                par = calibrate(cx, cy, w[ca], kind)
                info["models"][key] = dict(params=par, **diag)
                q = reversal(x, par)
                preds[kind] = q
                loss = -yy * np.log(q) - (1.0 - yy) * np.log1p(-q)
                for label, mask in (
                    ("all", np.ones(len(weight), bool)),
                    ("dense", strong),
                ):
                    totals[label].setdefault(key, np.zeros(size))[:] += np.bincount(
                        users[mask], weights=weight[mask] * loss[mask], minlength=size
                    )
            for label, mask in (("all", np.ones(len(weight), bool)), ("dense", strong)):
                for name, val in dict(
                    weight=np.ones(len(x)), actual=yy, **preds
                ).items():
                    bins.setdefault(base + "_" + label, {}).setdefault(
                        name, np.zeros(len(CUTS) - 1)
                    )[:] += np.bincount(
                        ix[mask],
                        weights=weight[mask] * val[mask],
                        minlength=len(CUTS) - 1,
                    )
        del edges
    report["results"] = {}
    for label, tab in totals.items():
        mass = tab.pop("weight")
        row = report["results"][label] = dict(
            weight=float(mass.sum() / w.sum()),
            nll={k: float(v.sum() / mass.sum()) for k, v in tab.items()},
            contrasts={},
        )
        rng = np.random.default_rng(SEED)
        valid = np.flatnonzero(mass > 0)
        draw = rng.choice(valid, (2000, len(valid))).astype(np.int32)
        denom = mass[draw].sum(axis=1)
        for lhs, rhs in [
            (t + "_" + k, t + "_bt")
            for t in ("d", "du")
            for k in ("fixed", "floor", "sat")
        ] + [("du_bt", "d_bt"), ("du_sat", "d_sat"), ("du_floor", "d_floor")]:
            diff = tab[lhs] - tab[rhs]
            ci = np.percentile(diff[draw].sum(axis=1) / denom, [2.5, 97.5])
            row["contrasts"][lhs + "-" + rhs] = [
                float(diff.sum() / mass.sum()),
                *ci.tolist(),
            ]
        del draw
    report["bins"] = {}
    for key, tab in bins.items():
        mass = tab.pop("weight")
        report["bins"][key] = [
            dict(
                lo=lo,
                weight=float(m / mass.sum()),
                **{k: float(v[i] / m) if m else None for k, v in tab.items()},
            )
            for i, (lo, m) in enumerate(zip(CUTS, mass))
        ]
    assert sum(row["eval"] for row in report["folds"]) <= len(y)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / (protocol + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["results"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", choices=["a995", "combo92"])
    run(parser.parse_args().protocol)
