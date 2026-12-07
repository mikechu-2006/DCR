#!/usr/bin/env python
"""add_rules_column -- append the external-signal-only linear baseline ("rules").

The poster's "Sunny + MinaCalc" baseline is a linear head on z-scored
[msd_overall, sunny_star] fitted on train comparisons.  This helper fits that
head (exact BT NLL, L2 = 1e-3) on a uniform sample of within-player train
comparisons and appends the per-chart score as a new column to an existing
score parquet, so scripts/rank_metric_suite.py can evaluate it like any other
method.  It is dataset-agnostic: pass any step1 split table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit


def decode_offsets(n: int, offsets: np.ndarray):
    edge = 2 * n - 1
    disc = edge * edge - 8 * offsets.astype(np.float64)
    i = ((edge - np.sqrt(disc)) / 2.0).astype(np.int64)
    while True:
        before = i * (2 * n - i - 1) // 2
        bad = before > offsets
        if not bad.any():
            break
        i[bad] -= 1
    before = i * (2 * n - i - 1) // 2
    j = i + 1 + offsets - before
    return i, j


def sample_pairs(items, loss, groups, cap, rng):
    sizes = np.array([len(g) for g in groups], dtype=np.int64)
    c2 = sizes * (sizes - 1) // 2
    total = int(c2.sum())
    frac = cap / total
    ii, jj, yy = [], [], []
    for p in range(len(groups)):
        n = int(sizes[p]); m = int(c2[p])
        if m == 0:
            continue
        take = min(m, max(1, int(round(m * frac))))
        off = np.sort(rng.choice(m, size=take, replace=False))
        a, b = decode_offsets(n, off)
        idx = groups[p]
        ia, ib = items[idx[a]], items[idx[b]]
        la, lb = loss[idx[a]], loss[idx[b]]
        y = np.where(la < lb, 1.0, np.where(la == lb, 0.5, 0.0))
        ii.append(ia.astype(np.int32)); jj.append(ib.astype(np.int32))
        yy.append(y.astype(np.float32))
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(yy), total


def fit_bt(X, ia, ib, y, lam, maxiter=200):
    M = X.shape[0]
    rows = np.arange(y.size)
    diff = sp.csr_matrix(
        (np.r_[np.ones(y.size, np.float32), -np.ones(y.size, np.float32)],
         (np.r_[rows, rows], np.r_[ib, ia])), shape=(y.size, M))
    n = float(y.size)

    def f(w):
        u = diff @ (X @ w.astype(np.float32)).astype(np.float64)
        nll = np.logaddexp(0.0, u) - y * u
        du = (expit(u) - y).astype(np.float64)
        g = diff.T @ du
        return float(nll.mean()) + lam * float(w @ w), (X.T @ g) / n + 2.0 * lam * w

    r = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-7, ftol=1e-12))
    return r.x, float(r.fun)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--split-table", type=Path, required=True)
    ap.add_argument("--signals", type=Path,
                    default=Path("data/processed/rank_signals_1k.parquet"))
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="rules")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    scores = pd.read_parquet(args.scores)
    charts = scores["beatmap_id"].to_numpy(np.int64)
    pos = {int(b): i for i, b in enumerate(charts)}
    sig = pd.read_parquet(args.signals, columns=["beatmap_id", "sunny_star", "msd_overall"])
    sig = sig.set_index("beatmap_id").reindex(charts)
    ext = np.column_stack([sig["msd_overall"], sig["sunny_star"]]).astype(np.float32)
    split = pd.read_parquet(args.split_table,
                            columns=["player_id", "beatmap_id", "loss", "split"])
    split = split[split.split == "train"]
    split = split[split.beatmap_id.isin(pos)]
    split["row"] = split["beatmap_id"].map(pos).astype(np.int64)
    train_charts = np.unique(split["row"].to_numpy())
    mu = np.nanmean(ext[train_charts], 0); sd = np.nanstd(ext[train_charts], 0)
    sd[sd == 0] = 1
    Z = np.where(np.isfinite((ext - mu) / sd), (ext - mu) / sd, 0.0).astype(np.float32)
    groups = [np.asarray(g) for g in split.groupby("player_id", sort=False).indices.values()]
    ia, ib, y, total = sample_pairs(split["row"].to_numpy(np.int64),
                                    split["loss"].to_numpy(np.float64),
                                    groups, args.fit_pairs, rng)
    w, tr = fit_bt(Z, ia, ib, y, args.lam)
    d = (Z @ w.astype(np.float32)).astype(np.float64)
    scores[args.name] = np.where(np.isfinite(d), d, np.nan)
    scores.to_parquet(args.scores, index=False)
    meta = {"name": args.name, "fit_pairs": int(y.size), "train_pairs": int(total),
            "train_nll": float(tr), "lam": args.lam, "seed": args.seed,
            "weights": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}
    Path(args.scores).with_suffix(".rules.json").write_text(
        json.dumps(meta, indent=2) + "\n")
    print(f"[rules] fitted on {y.size:,}/{total:,} train comparisons; train_nll={tr:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
