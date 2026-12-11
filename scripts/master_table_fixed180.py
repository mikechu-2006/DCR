#!/usr/bin/env python3
"""Fixed-180 comparison metrics and validation-only Bradley–Terry fits."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import spearmanr


def pairs(rows: pd.DataFrame, pos: dict):
    """Within-player pairs with per-pair weights metadata."""
    ia, ib, yy, pn, pp = [], [], [], [], []
    for k, (pid, g) in enumerate(rows.groupby("player_id", sort=False)):
        ci = np.array([pos[int(b)] for b in g.beatmap_id])
        loss = g.loss.to_numpy()
        n = len(ci)
        if n < 2:
            continue
        i, j = np.triu_indices(n, 1)
        ia.append(ci[i]); ib.append(ci[j])
        yy.append(np.where(loss[i] < loss[j], 1.0,
                           np.where(loss[i] > loss[j], 0.0, 0.5)))
        pn.append(np.full(len(i), n))
        pp.append(np.full(len(i), k))
    return dict(ia=np.concatenate(ia).astype(np.int64),
                ib=np.concatenate(ib).astype(np.int64),
                y=np.concatenate(yy), pn=np.concatenate(pn),
                player=np.concatenate(pp),
                n_players=rows.player_id.nunique())


def weights(conv: str, pn: np.ndarray, n_players: int):
    c = pn * (pn - 1) / 2.0
    if conv == "pair":
        return np.ones(pn.size)
    if conv == "record":
        return pn / c
    if conv == "macro":
        return 1.0 / (n_players * c)
    raise ValueError(conv)


def fit_beta(d, ia, ib, y, w):
    dz = (d[ib] - d[ia]).astype(np.float64)

    def nll(b):
        z = b * dz
        return float((w * (np.logaddexp(0.0, z) - y * z)).sum() / w.sum())

    return float(minimize_scalar(nll, bounds=(1e-6, 1e3), method="bounded").x)


def chart_nll(d, ia, ib, y, beta, n_charts):
    z = beta * (d[ib] - d[ia])
    loss = np.logaddexp(0.0, z) - y * z
    s = np.bincount(ia, weights=loss, minlength=n_charts) + \
        np.bincount(ib, weights=loss, minlength=n_charts)
    c = np.bincount(ia, minlength=n_charts) + np.bincount(ib, minlength=n_charts)
    return float(np.mean((s / np.maximum(c, 1))[c > 0]))


def chart_spearman(d, rows, pos):
    resid = rows.loss - rows.groupby("player_id").loss.transform("mean")
    g = pd.DataFrame({"beatmap_id": rows.beatmap_id, "r": resid}).groupby(
        "beatmap_id").r.mean()
    ids = np.array([pos[int(b)] for b in g.index if int(b) in pos])
    val = np.array([v for b, v in zip(g.index, g.values) if int(b) in pos])
    rho = spearmanr(d[ids], val).statistic
    return float(rho) if np.isfinite(rho) else float("nan")


def player_spearman(d, rows, pos, min_l=10):
    num = den = 0.0
    rhos = []
    for _, g in rows.groupby("player_id", sort=False):
        idx = np.array([pos[int(b)] for b in g.beatmap_id])
        loss = g.loss.to_numpy()
        ok = np.isfinite(d[idx]) & np.isfinite(loss)
        if ok.sum() < min_l:
            continue
        rho = spearmanr(d[idx][ok], loss[ok]).statistic
        if not np.isfinite(rho):
            continue
        rhos.append(rho); num += ok.sum() * rho; den += ok.sum()
    return (num / den if den else float("nan"),
            float(np.mean(rhos)) if rhos else float("nan"))


def metrics_for(dv, dt, val, test, n_charts, pos_t):
    dv = np.asarray(dv, np.float64)
    d = np.asarray(dt, np.float64)
    out = {}
    betas = {}
    for conv in ("pair", "record", "macro"):
        b = fit_beta(dv, val["ia"], val["ib"], val["y"],
                     weights(conv, val["pn"], val["n_players"]))
        wt = weights(conv, test["pn"], test["n_players"])
        z = b * (d[test["ib"]] - d[test["ia"]])
        loss = np.logaddexp(0.0, z) - test["y"] * z
        out[conv] = float((wt * loss).sum() / wt.sum())
        betas[conv] = b
    out["chart"] = chart_nll(d, test["ia"], test["ib"], test["y"],
                             betas["record"], n_charts)
    lw, macro = player_spearman(d, test["rows"], pos_t)
    out["spearman_lw"] = lw
    out["spearman_macro"] = macro
    out["spearman_chart"] = chart_spearman(d, test["rows"], pos_t)
    z = betas["record"] * (d[test["ib"]] - d[test["ia"]])
    pred = np.where(z > 0, 1.0, np.where(z < 0, 0.0, 0.5))
    correct = (pred == test["y"]).astype(np.float64)
    out["sign_acc"] = float(np.mean(correct))          # literal / pair-weighted
    for conv in ("pair", "record", "macro"):
        wt = weights(conv, test["pn"], test["n_players"])
        out[f"acc_{conv}"] = float((wt * correct).sum() / wt.sum())
    s = np.bincount(test["ia"], weights=correct, minlength=n_charts) +         np.bincount(test["ib"], weights=correct, minlength=n_charts)
    c = np.bincount(test["ia"], minlength=n_charts) +         np.bincount(test["ib"], minlength=n_charts)
    out["acc_chart"] = float(np.mean((s / np.maximum(c, 1))[c > 0]))
    out["beta_record"] = betas["record"]
    return out


def bt_stack(Xv, Xt, y, ia, ib, w, lam=1e-3):
    mu, sd = Xv.mean(0), Xv.std(0)
    sd[sd == 0] = 1.0
    Xv, Xt = (Xv - mu) / sd, (Xt - mu) / sd
    Dv = Xv[ib] - Xv[ia]

    def f(w_):
        u = Dv @ w_
        loss = np.logaddexp(0.0, u) - y * u
        r = 1.0 / (1.0 + np.exp(-u)) - y
        g = Dv.T @ (w * r) / w.sum() + 2.0 * lam * w_
        return float((w * loss).sum() / w.sum() + lam * w_ @ w_), g

    r = minimize(f, np.zeros(Xv.shape[1]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=3000, gtol=1e-11, ftol=1e-15))
    return Xv @ r.x, Xt @ r.x, r.x
