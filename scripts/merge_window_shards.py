#!/usr/bin/env python3
"""Merge sharded per-window embedding npz files into one file per split."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", type=Path, required=True)
ap.add_argument("--num-shards", type=int, required=True)
ap.add_argument("--splits", default="train,val,test")
args = ap.parse_args()
for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
    parts = []
    for i in range(args.num_shards):
        p = args.dir / f"win_{split}_shard{i}.npz"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        z = np.load(p)
        parts.append((z["chart_ids"].astype(np.int64), z["ptr"].astype(np.int64),
                      z["u"], z["p"].astype(np.float32)))
    charts = []
    for cids, ptr, u, p in parts:
        for j, cid in enumerate(cids):
            a, b = int(ptr[j]), int(ptr[j + 1])
            charts.append((int(cid), u[a:b], p[a:b]))
    charts.sort(key=lambda t: t[0])
    us = [t[1] for t in charts]
    ps = [t[2] for t in charts]
    ptr = np.zeros(len(charts) + 1, dtype=np.int64)
    for j, u in enumerate(us):
        ptr[j + 1] = ptr[j] + len(u)
    out = args.dir / f"win_{split}.npz"
    np.savez_compressed(out, u=np.concatenate(us, axis=0), p=np.concatenate(ps),
                        ptr=ptr, chart_ids=np.array([t[0] for t in charts], dtype=np.int64))
    print(f"[merge] {split}: charts={len(charts)} windows={int(ptr[-1])} -> {out}")
