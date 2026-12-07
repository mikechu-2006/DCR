#!/usr/bin/env python3
"""Sweep Lp power at inference for a fixed per-window linear head.

Given precomputed window features (u, p, ptr, chart_ids) and a fit.json with
w/b, compute d_m(p) for each p and evaluate val record NLL / sign accuracy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

REPO = Path(__file__).resolve().parents[1]


def load_win(path):
    z = np.load(path)
    u = z["u"].astype(np.float32)
    p = z["p"].astype(np.float32)
    ptr = z["ptr"].astype(np.int64)
    ids = z["chart_ids"].astype(np.int64)
    win_chart = np.repeat(np.arange(len(ids)), np.diff(ptr))
    return u, p, win_chart, ids


def chart_scores(u, p, win_chart, w, b, power, nc):
    s = np.maximum(u @ w + b, 0.0)
    num = np.bincount(win_chart, weights=p * np.power(s, power), minlength=nc)
    den = np.bincount(win_chart, weights=p, minlength=nc)
    cnt = np.bincount(win_chart, minlength=nc)
    den = np.where(den > 0, den, cnt)
    return np.power(num / np.maximum(den, 1e-9), 1.0 / power)


def pairs(q):
    loss = q["loss"].to_numpy(np.float64)
    ci = q["ci"].to_numpy(np.int64)
    ia, ib, y, w, pl = [], [], [], [], []
    for k, g in enumerate(q.groupby("player_id", sort=False).indices.values()):
        g = np.asarray(g)
        n = len(g)
        if n < 2:
            continue
        ii, jj = np.triu_indices(n, 1)
        gi, gj = g[ii], g[jj]
        ia.append(ci[gi]); ib.append(ci[gj])
        y.append(np.where(loss[gi] < loss[gj], 1.0,
                         np.where(loss[gi] > loss[gj], 0.0, 0.5)))
        w.append(np.full(len(ii), 2.0 / (n - 1)))
        pl.append(np.full(len(ii), k))
    return (np.concatenate(ia), np.concatenate(ib), np.concatenate(y),
            np.concatenate(w), np.concatenate(pl))


def fit_beta(x, ia, ib, y, w):
    dz = (x[ib] - x[ia]).astype(np.float64)
    def nll(b):
        z = b * dz
        return float((w * (np.logaddexp(0.0, z) - y * z)).sum() / w.sum())
    return float(minimize_scalar(nll, bounds=(1e-6, 1e3), method="bounded").x)


def metrics(x, ia, ib, y, w, player, beta):
    z = beta * (x[ib] - x[ia])
    loss = np.logaddexp(0.0, z) - y * z
    cnt = np.bincount(player)
    sm = np.bincount(player, weights=loss)
    nz = cnt > 0
    pred = np.where(x[ib] - x[ia] > 0, 1.0,
                    np.where(x[ib] - x[ia] < 0, 0.0, 0.5))
    return {"pair": float(loss.mean()), "record": float((w * loss).sum() / w.sum()),
            "macro": float(np.mean(sm[nz] / cnt[nz])), "beta": float(beta),
            "sign_acc": float((pred == y).mean()), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--win-dir", type=Path, required=True)
    ap.add_argument("--fit-json", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--powers", default="1,2,3,4,5,6,8,10,12,16,20")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fit = json.loads(args.fit_json.read_text())
    w = np.asarray(fit["w"], dtype=np.float32)
    b = float(fit["b"])
    u, p, win_chart, ids = load_win(args.win_dir / "win_val.npz")
    sp = pd.read_parquet(args.split_table)
    q0 = sp[sp.split == "val"].copy()
    q0["loss"] = q0.loss.astype(np.float64)
    rows = []
    for power in [float(x) for x in args.powers.split(",") if x.strip()]:
        d = chart_scores(u, p, win_chart, w, b, power, len(ids))
        pos = {int(c): i for i, c in enumerate(ids)}
        q = q0[q0.beatmap_id.isin(pos)].copy()
        q["ci"] = np.array([pos[int(x)] for x in q.beatmap_id], dtype=np.int64)
        ia, ib, y, ww, pl = pairs(q)
        x = d
        beta = fit_beta(x, ia, ib, y, ww)
        mt = metrics(x, ia, ib, y, ww, pl, beta)
        mt.update({"power": power, "fit": str(args.fit_json)})
        rows.append(mt)
        print(f"[p-sweep] p={power:g} record={mt['record']:.6f} "
              f"pair={mt['pair']:.6f} sign={mt['sign_acc']:.6f} beta={beta:.4f}",
              flush=True)
    table = pd.DataFrame(rows).sort_values("power")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    best = table.loc[table["record"].idxmin()]
    print(f"[p-sweep] best record p={best.power:g} record={best.record:.6f}", flush=True)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()