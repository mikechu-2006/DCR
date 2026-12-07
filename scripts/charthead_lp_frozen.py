#!/usr/bin/env python3
"""Frozen D300k ChartHead applied per window, then Lp aggregation.

d_{m,w} = max(0, ChartHead(l2(h_w)))
d_m(p) = (sum_w p_w d_{m,w}^p / sum_w p_w)^(1/p)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar

REPO = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data2vec_main"))
sys.path.insert(0, str(REPO / "scripts"))
from step2_chart_encoder import ChartHead  # noqa: E402


def load_win(path):
    z = np.load(path)
    return (z["u"].astype(np.float32), z["p"].astype(np.float32),
            z["ptr"].astype(np.int64), z["chart_ids"].astype(np.int64))


def chart_scores(dw, p, win_chart, power, nc):
    num = np.bincount(win_chart, weights=p * np.power(dw, power), minlength=nc)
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
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--win-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=REPO / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--powers", default="1,2,4")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_args = ck.get("args") or {}
    dim = int(ck["cfg"]["model"]["dim"])
    head = ChartHead(dim, int(ck_args.get("hid", 256)),
                     float(ck_args.get("dropout", 0.1)))
    head.load_state_dict(ck["head"], strict=True)
    head.eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sp = pd.read_parquet(args.split_table)
    data = {}
    for split in ("train", "val", "test"):
        u, p, ptr, ids = load_win(args.win_dir / f"win_{split}.npz")
        nwin = np.diff(ptr)
        win_chart = np.repeat(np.arange(len(ids)), nwin)
        dw = []
        for k in range(0, len(u), 8192):
            with torch.no_grad():
                s = head(torch.from_numpy(u[k:k + 8192])).clamp_min(0.0)
            dw.append(s.numpy())
        dw = np.concatenate(dw)
        q0 = sp[sp.split == split].copy()
        q0["loss"] = q0.loss.astype(np.float64)
        pos = {int(c): i for i, c in enumerate(ids)}
        q = q0[q0.beatmap_id.isin(pos)].copy()
        q["ci"] = np.array([pos[int(x)] for x in q.beatmap_id], dtype=np.int64)
        ia, ib, y, w, pl = pairs(q)
        data[split] = dict(q=q, ia=ia, ib=ib, y=y, w=w, pl=pl, ids=ids)
        for power in [float(x) for x in args.powers.split(",") if x.strip()]:
            d = chart_scores(dw, p, win_chart, power, len(ids))
            pd.DataFrame({"beatmap_id": ids, "d": d}).to_parquet(
                args.out_dir / f"d_{split}_p{power:g}.parquet", index=False)
            data[split][f"d{power:g}"] = d

    rows = []
    for power in [float(x) for x in args.powers.split(",") if x.strip()]:
        key = f"d{power:g}"
        dv = data["val"]; dt = data["test"]
        bv = fit_beta(dv[key], dv["ia"], dv["ib"], dv["y"], dv["w"])
        mv = metrics(dv[key], dv["ia"], dv["ib"], dv["y"], dv["w"], dv["pl"], bv)
        mt = metrics(dt[key], dt["ia"], dt["ib"], dt["y"], dt["w"], dt["pl"], bv)
        rows.append({"power": power, "val": mv, "test": mt})
        print(f"[frozen] p={power:g} val_record={mv['record']:.6f} "
              f"val_sign={mv['sign_acc']:.6f} test_record={mt['record']:.6f} "
              f"test_sign={mt['sign_acc']:.6f} beta={bv:.4f}", flush=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()