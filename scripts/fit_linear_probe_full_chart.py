#!/usr/bin/env python3
"""Fit a linear chart-difficulty head on frozen full-chart embeddings.

Training objective is Gaussian logloss on y = loss_B - loss_A (repository
loss = log(1-ACC), higher is harder).  Evaluation is unchanged: BT rank NLL
with beta fitted on val and frozen on test.  A BT-trained head is kept as a
control.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402


def load_npz(path: Path):
    z = np.load(path)
    ids = z["ids"].astype(np.int64)
    x = z["z"].astype(np.float64)
    zg = z["zg"].astype(np.float64) if "zg" in z.files else None
    zm = z["zmean"].astype(np.float64) if "zmean" in z.files else None
    return ids, x, zg, zm


def whiten(z: np.ndarray) -> np.ndarray:
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    return z.astype(np.float64)


def fit_bt(Z, ia, ib, y, w, lam: float, maxiter: int = 500):
    sw = float(w.sum())
    nc, d = Z.shape
    w = w.astype(np.float64)

    def f(theta):
        s = Z @ theta
        u = s[ib] - s[ia]
        loss = np.logaddexp(0.0, u) - y * u
        r = expit(u) - y
        g = (Z.T @ (np.bincount(ib, weights=w * r, minlength=nc)
                    - np.bincount(ia, weights=w * r, minlength=nc))) / sw
        g += 2.0 * lam * theta
        return float((w * loss).sum() / sw + lam * float(theta @ theta)), g

    r = minimize(f, np.zeros(d, np.float64), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-10, ftol=1e-14))
    return r.x, float(r.fun)


def fit_gaussian(Z, ia, ib, y, w, lam: float, maxiter: int = 600):
    sw = float(w.sum())
    nc, d = Z.shape
    s_y = float(np.std(y))
    if not np.isfinite(s_y) or s_y <= 0:
        s_y = 1.0
    w0, _ = fit_bt(Z, ia, ib, y, w, 1e-3, maxiter=200)
    dx0 = Z[ib] @ w0 - Z[ia] @ w0
    sd_dx = float(np.std(dx0))
    beta_train = s_y / max(sd_dx, 1e-9)
    y = y.astype(np.float64)
    w = w.astype(np.float64)

    def f(theta):
        s = Z @ theta
        dx = s[ib] - s[ia]
        r = (y - beta_train * dx) / s_y
        loss = float((w * r * r).sum() / sw + lam * float(theta @ theta))
        coef = -2.0 * beta_train / (s_y * sw) * (w * r)
        g = (Z.T @ (np.bincount(ib, weights=coef, minlength=nc)
                    - np.bincount(ia, weights=coef, minlength=nc)))
        g += 2.0 * lam * theta
        return loss, g

    r = minimize(f, w0, jac=True, method="L-BFGS-B",
                 options=dict(maxiter=maxiter, gtol=1e-10, ftol=1e-14))
    return r.x, float(r.fun), beta_train, s_y


def eval_head(Z, w, ia, ib, y, ww, pp, beta=None):
    x = Z @ w
    if beta is None:
        beta, _ = fit_beta(x, ia, ib, y, ww)
    m = metrics(x, ia, ib, y, ww, pp, beta)
    return x, beta, m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--head", choices=["mean", "global"], default="mean")
    ap.add_argument("--pool", choices=["judgement", "mean"], default="judgement")
    ap.add_argument("--val-ids", type=Path, default=None,
                    help="optional val id whitelist (e.g. charts unseen in SSL)")
    ap.add_argument("--mode", choices=["gaussian", "bt"], default="gaussian")
    ap.add_argument("--lam-grid", default="1e-4,1e-3,1e-2,1e-1")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maxiter", type=int, default=400)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    lams = [float(x) for x in args.lam_grid.split(",") if x.strip()]
    split_df = pd.read_parquet(args.split_table)
    data = {}
    val_keep = None
    if args.val_ids is not None:
        val_keep = {int(x.strip()) for x in args.val_ids.read_text().splitlines()
                    if x.strip()}
    for split in ("train", "val", "test"):
        ids, z, zg, zm = load_npz(args.emb_dir / f"emb_{split}.npz")
        if args.head == "global":
            if zg is None:
                raise SystemExit(f"{split}: emb has no zg for --head global")
            z = zg
        elif args.pool == "mean":
            if zm is None:
                raise SystemExit(f"{split}: emb has no zmean for --pool mean")
            z = zm
        z = whiten(z)
        cmap = {int(b): i for i, b in enumerate(ids)}
        sub = split_df[split_df.split == split].copy()
        sub = sub[sub.beatmap_id.astype(int).isin(cmap)].reset_index(drop=True)
        if split == "val" and val_keep is not None:
            sub = sub[sub.beatmap_id.astype(int).isin(val_keep)].reset_index(drop=True)
        cap = args.max_pairs if split == "train" else 0
        ia, ib, y, w, pp = pair_arrays(sub, cmap, cap, args.seed)
        data[split] = dict(ids=ids, z=z, cmap=cmap, ia=ia, ib=ib, y=y, w=w, pp=pp,
                           rows=len(sub), sub_ids=sub.beatmap_id.astype(int).unique())
        print(f"[probe] {split}: charts={len(ids)} rows={len(sub)} pairs={len(y)}", flush=True)
    tr = data["train"]
    Z = tr["z"]
    # z-score over the train charts present in both the split table and the
    # embedding, not over every id in the embedding file (the a20d window store
    # contains extra ids outside fixed180).
    used = np.asarray([tr["cmap"][int(b)] for b in tr["sub_ids"]], dtype=np.int64)
    mu = Z[used].mean(axis=0)
    sd = Z[used].std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    for split in data:
        data[split]["z"] = (data[split]["z"] - mu) / sd

    best = None
    for lam in lams:
        t0 = time.time()
        if args.mode == "gaussian":
            w, fit_loss, beta_train, s_y = fit_gaussian(
                tr["z"], tr["ia"], tr["ib"], tr["y"], tr["w"], lam, args.maxiter)
        else:
            w, fit_loss = fit_bt(tr["z"], tr["ia"], tr["ib"], tr["y"], tr["w"], lam, args.maxiter)
            beta_train, s_y = float("nan"), float("nan")
        xv, beta, mv = eval_head(data["val"]["z"], w, data["val"]["ia"],
                                 data["val"]["ib"], data["val"]["y"],
                                 data["val"]["w"], data["val"]["pp"])
        rec = {"lam": lam, "fit_loss": fit_loss, "beta_train": beta_train,
               "s_y": s_y, "val": mv, "sec": time.time() - t0}
        print(f"[probe] lam={lam:g} val_record={mv['record']:.6f} "
              f"val_pair={mv['pair']:.6f} beta={mv['beta']:.4f} sec={rec['sec']:.1f}", flush=True)
        if best is None or mv["record"] < best[0]["val"]["record"]:
            best = (rec, w.copy(), beta)
    rec, w, beta = best
    xt, beta_test, mt = eval_head(data["test"]["z"], w, data["test"]["ia"],
                                  data["test"]["ib"], data["test"]["y"],
                                  data["test"]["w"], data["test"]["pp"], beta=beta)
    res = {"head": args.head, "mode": args.mode, "pool": args.pool,
           "best": rec, "test": mt,
           "beta_val": float(beta), "n_train_pairs": int(len(tr["y"])),
           "n_val_pairs": int(len(data["val"]["y"])),
           "n_test_pairs": int(len(data["test"]["y"])),
           "train_charts": int(len(used)),
           "val_charts": int(len(data["val"]["ids"])),
           "test_charts": int(len(data["test"]["ids"])),
           "val_restricted": bool(val_keep is not None)}
    for split in ("train", "val", "test"):
        x, _, _ = eval_head(data[split]["z"], w, data[split]["ia"], data[split]["ib"],
                            data[split]["y"], data[split]["w"], data[split]["pp"], beta=beta)
        pd.DataFrame({"beatmap_id": data[split]["ids"].astype(np.int64),
                      "x": x.astype(np.float64)}).to_parquet(
            out / f"scores_{split}.parquet", index=False)
    np.save(out / "w.npy", w)
    (out / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
