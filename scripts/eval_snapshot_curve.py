#!/usr/bin/env python3
"""Fit val beta and rank NLL for each d_val_views_*.parquet snapshot."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

REPO = Path(__file__).resolve().parents[1]


def pairs(q):
    loss = q["loss"].to_numpy(np.float64)
    ci = q["ci"].to_numpy(np.int64)
    ia, ib, y, w, p = [], [], [], [], []
    for k, g in enumerate(q.groupby("player_id", sort=False).indices.values()):
        g = np.asarray(g)
        n = len(g)
        if n < 2:
            continue
        ii, jj = np.triu_indices(n, 1)
        gi, gj = g[ii], g[jj]
        ia.append(gi); ib.append(gj)
        y.append(np.where(loss[gi] < loss[gj], 1.0,
                         np.where(loss[gi] > loss[gj], 0.0, 0.5)))
        w.append(np.full(len(ii), 2.0 / (n - 1)))
        p.append(np.full(len(ii), k))
    return (np.concatenate(ia), np.concatenate(ib), np.concatenate(y),
            np.concatenate(w), np.concatenate(p))


def fit_beta(d, ia, ib, y, w):
    dz = (d[ib] - d[ia]).astype(np.float64)
    def nll(b):
        z = b * dz
        return float((w * (np.logaddexp(0.0, z) - y * z)).sum() / w.sum())
    return float(minimize_scalar(nll, bounds=(1e-6, 1e3), method="bounded").x)


def metrics(d, ia, ib, y, w, player, beta):
    z = beta * (d[ib] - d[ia])
    loss = np.logaddexp(0.0, z) - y * z
    cnt = np.bincount(player)
    sm = np.bincount(player, weights=loss)
    nz = cnt > 0
    return {"pair": float(loss.mean()), "record": float((w * loss).sum() / w.sum()),
            "macro": float(np.mean(sm[nz] / cnt[nz])), "beta": float(beta),
            "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    split_df = pd.read_parquet(args.split_table)
    q0 = split_df[split_df.split == "val"].copy()
    q0["loss"] = q0.loss.astype(np.float64)
    rows = []
    files = sorted(args.run_dir.glob("d_val_views_*.parquet"))
    for f in files:
        m = re.search(r"d_val_views_(\d+)\.parquet$", f.name)
        if not m:
            continue
        views = int(m.group(1))
        d = pd.read_parquet(f).drop_duplicates("beatmap_id").set_index("beatmap_id")["d"]
        q = q0[q0.beatmap_id.isin(d.index)].copy()
        q["ci"] = d.reindex(q.beatmap_id.astype(int)).to_numpy(np.float64)
        q = q[np.isfinite(q.ci)].reset_index(drop=True)
        ia, ib, y, w, p = pairs(q)
        beta = fit_beta(q["ci"].to_numpy(), ia, ib, y, w)
        mt = metrics(q["ci"].to_numpy(), ia, ib, y, w, p, beta)
        mt.update({"views": views, "file": f.name, "charts": int(q.beatmap_id.nunique())})
        rows.append(mt)
        print(f"[curve] views={views} record={mt['record']:.6f} pair={mt['pair']:.6f} "
              f"macro={mt['macro']:.6f} beta={beta:.4f}", flush=True)
    if not rows:
        raise SystemExit(f"no d_val_views_*.parquet in {args.run_dir}")
    table = pd.DataFrame(rows).sort_values("views")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    best = table.loc[table["record"].idxmin()]
    print(f"[curve] best val record views={int(best.views)} record={best.record:.6f} "
          f"beta={best.beta:.4f}", flush=True)
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()