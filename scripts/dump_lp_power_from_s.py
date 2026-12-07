#!/usr/bin/env python3
"""Write d_val/d_test for one Lp power from a precomputed s_w npz."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s-dir", type=Path, required=True,
                    help="directory with win_val_s.npz / win_test_s.npz")
    ap.add_argument("--power", type=float, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        z = np.load(args.s_dir / f"win_{split}_s.npz")
        s = z["s"].astype(np.float32)
        p = z["p"].astype(np.float32)
        ptr = z["ptr"].astype(np.int64)
        ids = z["chart_ids"].astype(np.int64)
        wc = np.repeat(np.arange(len(ids)), np.diff(ptr))
        d = np.maximum(s, 0.0)
        num = np.bincount(wc, weights=p * np.power(d, args.power), minlength=len(ids))
        den = np.bincount(wc, weights=p, minlength=len(ids))
        cnt = np.bincount(wc, minlength=len(ids))
        den = np.where(den > 0, den, cnt)
        d = np.power(num / np.maximum(den, 1e-9), 1.0 / args.power)
        pd.DataFrame({"beatmap_id": ids, "d": d.astype(np.float64)}).to_parquet(
            args.out_dir / f"d_{split}.parquet", index=False)
        print(f"[dump-s] {split} charts={len(ids)} d_mean={d.mean():.4f} d_std={d.std():.4f}",
              flush=True)


if __name__ == "__main__":
    main()