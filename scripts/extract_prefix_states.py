#!/usr/bin/env python
"""Extract causal prefix states z_i from the frozen pretrained upper Transformer.

z_i = U([0, i]) at core position i.  One row per (beatmap_id, core_idx) in the
core cache, plus one CLS / chart-stat row per chart (for the T0 tail head).

The prefix encoder is frozen; this is a CPU-friendly forward-only pass.
Long charts are split into <=1024-core segments exactly like pretraining, so
z_i at a segment start only sees that segment's prefix (documented boundary).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from dcr.core_readout import (  # noqa: E402
    DIM,
    CoreCache,
    CoreReadout,
    cores_from_frames,
    segment_bounds,
)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core-cache", default="data/processed/h4c_a20d_core_states")
    ap.add_argument("--chart-lengths", default="data/processed/h4c_a20d_window_notes.parquet")
    ap.add_argument("--split-table", default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--max-segments", type=int, default=0,
                    help="debug: stop after this many segments")
    ap.add_argument("--shift", type=int, default=0,
                    help="0 = z_i sees [0,i]; 1 = z_i sees [0,i-1] (previous core state)")
    ap.add_argument("--log-every", type=int, default=50)
    return ap.parse_args(argv)


def load_backbone(path: str, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    model = CoreReadout(
        dim=int(a.get("dim", DIM)),
        layers=int(a.get("layers", 12)),
        heads=int(a.get("heads", 8)),
        ff_mult=int(a.get("ff_mult", 4)),
        dropout=0.0,
    )
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected:
        raise SystemExit(f"unexpected keys: {unexpected[:5]}")
    if missing:
        print(f"[prefix] WARN missing keys: {missing[:5]}", flush=True)
    model.to(device).eval()
    return model, a


def chart_rows(index: pd.DataFrame, bid: int):
    sub = index[index["beatmap_id"] == int(bid)]
    return sub.sort_values("core_idx", kind="stable")


def main(argv=None) -> int:
    a = parse_args(argv)
    device = torch.device(a.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(32, torch.get_num_threads())))
    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    lengths = {}
    if Path(a.chart_lengths).exists():
        df = pd.read_parquet(a.chart_lengths)
        if "n_frames" in df.columns:
            lengths = {int(k): int(v) for k, v in
                       df.groupby("beatmap_id")["n_frames"].max().items()}
    split_df = pd.read_parquet(a.split_table, columns=["beatmap_id", "split"])
    split_df = split_df.drop_duplicates("beatmap_id")
    model, cfg = load_backbone(a.ckpt, device)
    dtype = np.float16 if a.dtype == "fp16" else np.float32
    print(f"[prefix] ckpt={a.ckpt} device={device} dim={cfg.get('dim')} "
          f"layers={cfg.get('layers')} causal=True", flush=True)

    for split in [s.strip() for s in a.splits.split(",") if s.strip()]:
        cache = CoreCache(a.core_cache, split)
        # Extract every chart in the core-cache split, not only the fixed180
        # subset: probe_stamina_prefix.load_cores walks the same core index, and
        # row alignment must be exact even for charts without fixed180 labels.
        ids = [int(x) for x in cache.chart_ids]
        if a.limit_charts:
            ids = ids[: a.limit_charts]
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        h_path = split_dir / "h.bin"
        rows = {"beatmap_id": [], "core_idx": [], "n": [], "t_ms": []}
        chart_rows_out = []
        n_pos = 0
        n_segments = 0
        t0 = time.time()
        with open(h_path, "wb") as fh:
            for ci, bid in enumerate(ids):
                nf = lengths.get(int(bid), 0)
                if nf <= 0:
                    a0, b0 = cache.offsets[int(bid)]
                    n_cores = int(cache._ci[a0:b0].max()) + 1
                else:
                    n_cores = cores_from_frames(nf)
                h, p = cache.chart(int(bid), n_cores)
                sub = chart_rows(cache.index, int(bid))
                core_idx = sub.core_idx.to_numpy(np.int64)
                z_by_core = {}
                cls_list = []
                seg_cores = []
                seg_base = 0
                for start, length in segment_bounds(n_cores, 1024):
                    hh = torch.from_numpy(h[start:start + length]).float().unsqueeze(0).to(device)
                    pp = torch.from_numpy(p[start:start + length]).float().unsqueeze(0).to(device)
                    mask = torch.zeros_like(pp, dtype=torch.bool)
                    pad = torch.zeros_like(pp, dtype=torch.bool)
                    pos = torch.arange(start, start + length, dtype=torch.float32,
                                       device=device).unsqueeze(0)
                    with torch.no_grad():
                        _rec, core, cls = model(hh, pp, mask, pad, pos, causal=True)
                    core = core[0].float().cpu().numpy()
                    cls_list.append(cls[0].float().cpu().numpy())
                    if not seg_cores:
                        seg_base = int(start)
                    seg_cores.append(core)
                    n_segments += 1
                    if a.max_segments and n_segments >= a.max_segments:
                        break
                if seg_cores:
                    full = np.concatenate(seg_cores, axis=0)
                    if a.shift <= 0:
                        for j in range(len(full)):
                            z_by_core[seg_base + j] = full[j]
                    else:
                        # z_i = state after cores [0, i-shift]; the first
                        # "shift" positions have no history and stay zero.
                        for j in range(len(full)):
                            k = j - a.shift
                            if k >= 0:
                                z_by_core[seg_base + j] = full[k]
                if not z_by_core:
                    continue
                for k, ci_core in enumerate(core_idx):
                    z = z_by_core.get(int(ci_core))
                    if z is None:
                        z = np.zeros(DIM, np.float32)
                    np.asarray(z, dtype=dtype).tofile(fh)
                    rows["beatmap_id"].append(int(bid))
                    rows["core_idx"].append(int(ci_core))
                    rows["n"].append(float(sub.n.iloc[k]))
                    rows["t_ms"].append(float(sub.t_ms.iloc[k]))
                    n_pos += 1
                # chart-level CLS + stats for T0
                if cls_list:
                    cls = np.mean(np.stack(cls_list, axis=0), axis=0).astype(np.float32)
                    P = float(p.sum())
                    empty = float((p <= 0).mean()) if n_cores else 0.0
                    chart_rows_out.append({
                        "beatmap_id": int(bid),
                        "cls": cls.tolist(),
                        "log_seconds": float(np.log1p(nf / 100.0)) if nf else 0.0,
                        "log_notes": float(np.log1p(P)),
                        "empty_frac": empty,
                        "n_cores": int(n_cores),
                    })
                if a.log_every and ((ci + 1) % a.log_every == 0 or ci + 1 == len(ids)):
                    print(f"[prefix] {split} {ci+1}/{len(ids)} charts "
                          f"segments={n_segments} rows={n_pos} "
                          f"{time.time()-t0:.1f}s", flush=True)
                if a.max_segments and n_segments >= a.max_segments:
                    break
        idx = pd.DataFrame({
            "beatmap_id": np.asarray(rows["beatmap_id"], np.int64),
            "core_idx": np.asarray(rows["core_idx"], np.int32),
            "n": np.asarray(rows["n"], np.float32),
            "t_ms": np.asarray(rows["t_ms"], np.float64),
        })
        idx.to_parquet(split_dir / "index.parquet", index=False)
        if chart_rows_out:
            pd.DataFrame(chart_rows_out).to_parquet(split_dir / "charts.parquet", index=False)
        meta = {
            "split": split, "n_charts": int(len(ids)), "n_rows": int(n_pos),
            "n_segments": int(n_segments), "dtype": a.dtype,
            "h_bytes": int(n_pos * DIM * np.dtype(dtype).itemsize),
            "causal": True, "max_segment": 1024,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (split_dir / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
        print(f"[prefix] {split} done {meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
