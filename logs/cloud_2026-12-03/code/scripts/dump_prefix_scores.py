#!/usr/bin/env python
"""Dump per-core S scores (d_i, s_i) from the frozen prefix states.

s_i = z_i @ w_s   (prefix/stamina correction, mode=s head)
d_i = h_i @ w_e2  (fixed local E2 difficulty head, applied to the *core* z-row
                   equivalent is not the same thing -- see note)

NOTE on d: the core cache h used by the E2 head lives in
data/processed/h4c_a20d_core_states; the prefix cache h.bin stores the frozen
upper-Transformer states z_i.  To get d_i we therefore re-read the core cache
h and dot it with w_e2, which is exactly what probe_stamina_prefix does.

Outputs, under --out:
  cores_<split>.parquet   beatmap_id, core_idx, n, t_ms, d, s
  charts_<split>.parquet  per-chart summary of d/s (mean, std, slope, halves)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DIM = 512


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core-cache", default="data/processed/h4c_a20d_core_states")
    ap.add_argument("--prefix-cache", default="data/processed/h4c_a20d_prefix_states")
    ap.add_argument("--w-s", default="results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/prefix_s/w_s.npy")
    ap.add_argument("--w-d", default="results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/w_e2.npy")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--out", default="results/d2v_e1_e3/h4c/a20d/fixed180_a995/s1/prefix_s/cores")
    return ap.parse_args(argv)


def core_matrix(core_dir: Path, split: str):
    """Core-cache h (float16) + index rows, in the same order as the cache."""
    d = core_dir / split
    h = np.memmap(d / "h.bin", dtype=np.float16, mode="r").reshape(-1, DIM)
    idx = pd.read_parquet(d / "index.parquet")
    if len(h) != len(idx):
        raise SystemExit(f"{split}: core h rows {len(h)} != index {len(idx)}")
    return h, idx


def prefix_matrix(prefix_dir: Path, split: str):
    h = np.memmap(prefix_dir / split / "h.bin", dtype=np.float16, mode="r").reshape(-1, DIM)
    idx = pd.read_parquet(prefix_dir / split / "index.parquet")
    if len(h) != len(idx):
        raise SystemExit(f"{split}: prefix h rows {len(h)} != index {len(idx)}")
    return h, idx


def chart_summary(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bid, g in df.groupby("beatmap_id", sort=True):
        g = g.sort_values("core_idx")
        n = len(g)
        s = g["s"].to_numpy(np.float64)
        d = g["d"].to_numpy(np.float64)
        t = g["t_ms"].to_numpy(np.float64)
        x = np.arange(n, dtype=np.float64) / max(n - 1, 1)
        tt = (t - t[0]) / max(t[-1] - t[0], 1.0)
        half = n // 2
        rows.append({
            "beatmap_id": int(bid),
            "n_cores": n,
            "s_mean": float(s.mean()),
            "s_std": float(s.std()),
            "s_min": float(s.min()),
            "s_max": float(s.max()),
            "s_first": float(s[: max(1, n // 5)].mean()),
            "s_last": float(s[-max(1, n // 5):].mean()),
            "d_mean": float(d.mean()),
            "d_std": float(d.std()),
            "d_first": float(d[: max(1, n // 5)].mean()),
            "d_last": float(d[-max(1, n // 5):].mean()),
            "s_slope_pos": float(np.polyfit(x, s, 1)[0]) if n > 2 else 0.0,
            "s_slope_t": float(np.polyfit(tt, s, 1)[0]) if n > 2 else 0.0,
            "d_slope_t": float(np.polyfit(tt, d, 1)[0]) if n > 2 else 0.0,
            "corr_s_d": float(np.corrcoef(s, d)[0, 1]) if n > 2 and s.std() > 0 else 0.0,
            "corr_s_t": float(np.corrcoef(s, t)[0, 1]) if n > 2 and s.std() > 0 else 0.0,
            "corr_d_t": float(np.corrcoef(d, t)[0, 1]) if n > 2 and d.std() > 0 else 0.0,
            "secs": float((t[-1] - t[0]) / 1000.0),
            "s_half_delta": float(s[half:].mean() - s[:half].mean()),
            "d_half_delta": float(d[half:].mean() - d[:half].mean()),
        })
    out = pd.DataFrame(rows)
    if not meta.empty:
        out = out.merge(meta, on="beatmap_id", how="left")
    return out


def main(argv=None) -> int:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    w_s = np.load(a.w_s).astype(np.float32).reshape(-1)
    w_d = np.load(a.w_d).astype(np.float32).reshape(-1)
    print(f"[dump] w_s |{np.linalg.norm(w_s):.4f}|  w_d |{np.linalg.norm(w_d):.4f}|", flush=True)

    meta_path = ROOT / "data/processed/beatmap_meta_full.csv"
    want = ["beatmap_id", "beatmapset_id", "version", "star", "bpm", "hit_length", "count_total"]
    meta = pd.read_csv(meta_path, usecols=want).drop_duplicates("beatmap_id") if meta_path.exists() else pd.DataFrame()

    for split in [s.strip() for s in a.splits.split(",") if s.strip()]:
        t0 = time.time()
        ch, cidx = core_matrix(Path(a.core_cache), split)
        ph, pidx = prefix_matrix(Path(a.prefix_cache), split)
        n = min(len(ph), len(ch))
        if not np.array_equal(pidx["beatmap_id"].to_numpy()[:n], cidx["beatmap_id"].to_numpy()[:n]) or \
           not np.array_equal(pidx["core_idx"].to_numpy()[:n], cidx["core_idx"].to_numpy()[:n]):
            raise SystemExit(f"{split}: prefix/core index mismatch")
        s = np.empty(n, np.float32)
        d = np.empty(n, np.float32)
        for st in range(0, n, a.chunk):
            en = min(st + a.chunk, n)
            z = np.asarray(ph[st:en], dtype=np.float32)
            h = np.asarray(ch[st:en], dtype=np.float32)
            s[st:en] = z @ w_s
            d[st:en] = h @ w_d
        df = pd.DataFrame({
            "beatmap_id": pidx["beatmap_id"].to_numpy()[:n].astype(np.int64),
            "core_idx": pidx["core_idx"].to_numpy()[:n].astype(np.int32),
            "n": pidx["n"].to_numpy()[:n].astype(np.float32),
            "t_ms": pidx["t_ms"].to_numpy()[:n].astype(np.float32),
            "d": d,
            "s": s,
        })
        df.to_parquet(out / f"cores_{split}.parquet", index=False)
        cs = chart_summary(df, meta)
        cs.to_parquet(out / f"charts_{split}.parquet", index=False)
        print(f"[dump] {split}: rows={n} charts={len(cs)} "
              f"s_mean={s.mean():.4f} s_std={s.std():.4f} "
              f"secs={time.time()-t0:.1f}", flush=True)
    (out / "manifest.json").write_text(json.dumps({
        "w_s": a.w_s, "w_d": a.w_d, "core_cache": a.core_cache,
        "prefix_cache": a.prefix_cache, "splits": a.splits,
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
