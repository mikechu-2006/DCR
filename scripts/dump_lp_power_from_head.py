#!/usr/bin/env python3
"""Write d_train/val/test for one Lp power from precomputed window features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_win(path):
    z = np.load(path)
    u = z["u"].astype(np.float32)
    p = z["p"].astype(np.float32)
    ptr = z["ptr"].astype(np.int64)
    ids = z["chart_ids"].astype(np.int64)
    win_chart = np.repeat(np.arange(len(ids)), np.diff(ptr))
    return u, p, win_chart, ids


def scores(u, p, win_chart, w, b, power, nc):
    s = np.maximum(u @ w + b, 0.0)
    num = np.bincount(win_chart, weights=p * np.power(s, power), minlength=nc)
    den = np.bincount(win_chart, weights=p, minlength=nc)
    cnt = np.bincount(win_chart, minlength=nc)
    den = np.where(den > 0, den, cnt)
    return np.power(num / np.maximum(den, 1e-9), 1.0 / power)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--win-dir", type=Path, required=True)
    ap.add_argument("--fit-json", type=Path, required=True)
    ap.add_argument("--power", type=float, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    fit = json.loads(args.fit_json.read_text())
    w = np.asarray(fit["w"], dtype=np.float32)
    b = float(fit["b"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        u, p, win_chart, ids = load_win(args.win_dir / f"win_{split}.npz")
        d = scores(u, p, win_chart, w, b, args.power, len(ids))
        pd.DataFrame({"beatmap_id": ids.astype(np.int64),
                      "d": d.astype(np.float64)}).to_parquet(
            args.out_dir / f"d_{split}.parquet", index=False)
        print(f"[dump] {split} charts={len(ids)} d_mean={d.mean():.4f} d_std={d.std():.4f}",
              flush=True)


if __name__ == "__main__":
    main()