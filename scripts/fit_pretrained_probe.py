#!/usr/bin/env python3
"""Fit a linear Bradley-Terry probe on frozen pretrained a20d chart embeddings.

The encoder is never updated ("pretrained only, no fine-tune"); only a 512-d
linear difficulty head is fitted on fixed180 TRAIN within-player pairs.
Outputs d_train/d_val/d_test parquet that can be fed to
scripts/eval_d_ext5_fixed180.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

REPO = Path(__file__).resolve().parents[1]


def load_emb(path: Path):
    z = np.load(path)
    return z["ids"].astype(np.int64), z["z"].astype(np.float32)


def build_pairs(df: pd.DataFrame, cmap: dict[int, int], cap: int, seed: int = 0):
    loss = df["loss"].to_numpy(np.float64)
    bids = df["beatmap_id"].astype(int).to_numpy()
    rows = np.array([cmap[int(b)] for b in bids], dtype=np.int64)
    ia, ib, yy = [], [], []
    for g in df.groupby("player_id", sort=False).indices.values():
        g = np.asarray(g)
        n = len(g)
        if n < 2:
            continue
        ii, jj = np.triu_indices(n, 1)
        gi, gj = g[ii], g[jj]
        y = np.where(loss[gi] < loss[gj], 1.0,
                     np.where(loss[gi] > loss[gj], 0.0, 0.5))
        ia.append(rows[gi]); ib.append(rows[gj]); yy.append(y)
    ia = np.concatenate(ia); ib = np.concatenate(ib); y = np.concatenate(yy)
    if cap and len(y) > cap:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), size=cap, replace=False)
        ia, ib, y = ia[idx], ib[idx], y[idx]
    return ia, ib, y


def fit_bt(Z, ia, ib, y, lam: float, maxiter: int = 300):
    N = float(len(y))
    nc = Z.shape[0]

    def f(w):
        s = Z @ w
        u = s[ib] - s[ia]
        loss = np.logaddexp(0.0, u) - y * u
        r = expit(u) - y
        g = (Z.T @ (np.bincount(ib, weights=r, minlength=nc)
                    - np.bincount(ia, weights=r, minlength=nc))) / N + 2.0 * lam * w
        return float(loss.mean() + lam * float(w @ w)), g

    t0 = time.time()
    r = minimize(f, np.zeros(Z.shape[1], np.float64), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-10, ftol=1e-14))
    return r.x, float(r.fun), time.time() - t0


def beta_nll(x, ia, ib, y, w, beta=None):
    dz = (x[ib] - x[ia]).astype(np.float64)
    if beta is None:
        from scipy.optimize import minimize_scalar
        beta = float(minimize_scalar(
            lambda b: float((w * (np.logaddexp(0.0, b * dz) - y * b * dz)).sum() / w.sum()),
            bounds=(1e-6, 1e3), method="bounded").x)
    z = beta * dz
    return beta, float((w * (np.logaddexp(0.0, z) - y * z)).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--maxiter", type=int, default=300)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    split = pd.read_parquet(args.split_table)
    data = {}
    for s in ("train", "val", "test"):
        ids, z = load_emb(args.emb_dir / f"emb_{s}.npz")
        data[s] = (ids, z, {int(b): i for i, b in enumerate(ids)})
        print(f"[probe] {s}: {z.shape}", flush=True)
    ids_tr, Ztr, cmap_tr = data["train"]
    df_tr = split[(split.split == "train") & split.beatmap_id.astype(int).isin(set(cmap_tr))]
    ia, ib, y = build_pairs(df_tr, cmap_tr, args.max_pairs)
    w = np.ones_like(y, dtype=np.float64)
    print(f"[probe] train rows={len(df_tr)} pairs={len(y)}", flush=True)
    wt, fit_nll, sec = fit_bt(Ztr, ia, ib, y, args.lam, args.maxiter)
    print(f"[probe] fit {sec:.1f}s nll={fit_nll:.6f} w_norm={np.linalg.norm(wt):.4f}", flush=True)
    beta_tr, train_nll = beta_nll(Ztr @ wt, ia, ib, y, w)
    res = {"fit_nll": fit_nll, "train_nll": train_nll, "train_beta": beta_tr,
           "pairs": int(len(y)), "rows": int(len(df_tr)), "lam": args.lam,
           "fit_sec": sec, "w": wt.tolist()}
    for s in ("train", "val", "test"):
        ids, Z, _ = data[s]
        d = (Z @ wt).astype(np.float64)
        pd.DataFrame({"beatmap_id": ids.astype(np.int64), "d": d}).to_parquet(
            out / f"d_{s}.parquet", index=False)
        res[f"n_{s}_charts"] = int(len(ids))
    (out / "probe_fit.json").write_text(json.dumps(res, indent=2) + "\n")
    print("[probe] WROTE", out, flush=True)


if __name__ == "__main__":
    main()
