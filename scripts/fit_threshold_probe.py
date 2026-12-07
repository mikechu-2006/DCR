#!/usr/bin/env python3
"""Fit a per-window linear head with DCR threshold pooling (frozen a20d features).

Model:
    d_{m,w} = w^T u_{m,w}                 (u already L2-normalised, bias-free)
    x_m      = threshold_pool(d_m, p_m, valid, delta)
             = max_k (S_k - delta*P_m)/W_k
Fit w by pairwise BT NLL (pair-uniform) on train within-player pairs using an
active-set / convex-subproblem loop:
    fix A_m = {w : d_{m,w} > x_m}
    x_m = w^T U_m - delta*P_m/P_{A_m}
    U_m = sum_{A_m} p u / P_{A_m}
    -> convex weighted logistic regression in w; update x/A, repeat.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(REPO))
from dcr.threshold_pool import threshold_pool  # noqa: E402

torch.set_num_threads(8)


def load_dense(path: Path):
    z = np.load(path)
    H = torch.from_numpy(z["H"].astype(np.float32))
    p = torch.from_numpy(z["p"].astype(np.float32))
    valid = torch.from_numpy(z["valid"].astype(bool))
    ids = z["chart_ids"].astype(np.int64)
    return H, p, valid, ids


def rows_for(split_df, split, ids):
    pos = {int(b): i for i, b in enumerate(ids)}
    q = split_df[split_df.split == split].copy()
    q = q[[int(b) in pos for b in q.beatmap_id.astype(int)]].reset_index(drop=True)
    q["ci"] = np.array([pos[int(b)] for b in q.beatmap_id.astype(int)], dtype=np.int64)
    q["loss"] = q.loss.astype(np.float64)
    return q


def pair_arrays(q):
    loss = q.loss.to_numpy(np.float64)
    ci = q.ci.to_numpy(np.int64)
    ia, ib, yy = [], [], []
    for g in q.groupby("player_id", sort=False).indices.values():
        g = np.asarray(g)
        n = len(g)
        if n < 2:
            continue
        ii, jj = np.triu_indices(n, 1)
        gi, gj = g[ii], g[jj]
        y = np.where(loss[gi] < loss[gj], 1.0, np.where(loss[gi] > loss[gj], 0.0, 0.5))
        ia.append(ci[gi]); ib.append(ci[gj]); yy.append(y)
    return (torch.from_numpy(np.concatenate(ia)), torch.from_numpy(np.concatenate(ib)),
            torch.from_numpy(np.concatenate(yy).astype(np.float32)))


def bt_scores(x, ia, ib, y, lam, w):
    z = x[ib] - x[ia]
    return (torch.logaddexp(torch.zeros_like(z), z) - y * z).mean() + lam * (w @ w)


def fit_fixed_active(U, off, ia, ib, y, w0, lam, maxiter):
    w = w0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w], max_iter=maxiter, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        x = U @ w + off
        loss = bt_scores(x, ia, ib, y, lam, w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach()


def active_features(H, p, valid, active, delta):
    pa = p * active.float() * valid.float()
    PA = pa.sum(1)
    U = (H * pa[:, :, None]).sum(1) / PA.clamp_min(1e-9)[:, None]
    P = (p * valid.float()).sum(1)
    off = -delta * P / PA.clamp_min(1e-9)
    U = torch.where((PA > 0)[:, None], U, torch.zeros_like(U))
    off = torch.where(PA > 0, off, torch.zeros_like(off))
    return U, off, PA


def exact_scores(H, p, valid, w, delta):
    d = H @ w
    x, active, diag = threshold_pool(d, p, valid, delta)
    return x, active, diag


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dense-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--delta", type=float, default=0.035)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--max-outer", type=int, default=6)
    ap.add_argument("--maxiter", type=int, default=100)
    ap.add_argument("--init-w", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    split_df = pd.read_parquet(args.split_table)

    data = {}
    for split in ("train", "val", "test"):
        H, p, valid, ids = load_dense(args.dense_dir / f"dense_{split}.npz")
        q = rows_for(split_df, split, ids)
        ia, ib, y = pair_arrays(q)
        data[split] = dict(H=H, p=p, valid=valid, ids=ids, ia=ia, ib=ib, y=y, q=q)
        print(f"[thr] {split}: charts={len(ids)} windows={int(valid.sum())} pairs={len(y)}",
              flush=True)

    tr = data["train"]
    if args.init_w and args.init_w.exists():
        w = torch.tensor(json.load(open(args.init_w))["w"], dtype=torch.float32)
    else:
        w = torch.zeros(tr["H"].size(-1))
    print(f"[thr] delta={args.delta} init_norm={float(w.norm()):.3f}", flush=True)

    prev = None
    for it in range(args.max_outer):
        x, active, diag = exact_scores(tr["H"], tr["p"], tr["valid"], w, args.delta)
        if prev is not None and torch.equal(active, prev):
            print(f"[thr] outer {it}: active set stable", flush=True)
            break
        prev = active.clone()
        U, off, PA = active_features(tr["H"], tr["p"], tr["valid"], active, args.delta)
        w = fit_fixed_active(U, off, tr["ia"], tr["ib"], tr["y"], w, args.lam, args.maxiter)
        x = U @ w + off
        print(f"[thr] outer {it}: mean_active={float(active.sum(1).float().mean()):.2f} "
              f"loss={float(bt_scores(x, tr['ia'], tr['ib'], tr['y'], args.lam, w)):.6f}",
              flush=True)

    with torch.no_grad():
        for split in ("train", "val", "test"):
            d = data[split]
            x, active, diag = exact_scores(d["H"], d["p"], d["valid"], w, args.delta)
            pd.DataFrame({"beatmap_id": d["ids"].astype(np.int64),
                          "d": x.numpy().astype(np.float64)}).to_parquet(
                out / f"d_{split}.parquet", index=False)
        x, active, diag = exact_scores(tr["H"], tr["p"], tr["valid"], w, args.delta)
        stats = {"delta": args.delta, "lam": args.lam, "w": w.numpy().tolist(),
                 "n_train_charts": int(len(tr["ids"])), "n_train_pairs": int(len(tr["y"])),
                 "active_mean": float(active.sum(1).float().mean()),
                 "active_frac": float(active.float().mean()),
                 "dead_frac": float((active.sum(1) == 0).float().mean())}
    (out / "fit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("[thr] WROTE", out, "mean_active", stats["active_mean"],
          "active_frac", stats["active_frac"], flush=True)


if __name__ == "__main__":
    main()
