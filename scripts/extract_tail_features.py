#!/usr/bin/env python
"""Extract bidirectional CLS + hbar + chart stats for the T0b tail head.

The causal prefix extractor's CLS is isolated by the causal mask and is constant
across charts.  This script runs the frozen upper Transformer *bidirectionally*
(one pass per segment) to get a real CLS, and also saves the judgment-weighted
mean core feature hbar and g = [log_seconds, log_notes, empty_frac].

T0b readout: x_C = w^T hbar + b^T g + v^T cls_bi.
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
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    return ap.parse_args(argv)


def load_backbone(path: str, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {})
    model = CoreReadout(dim=int(a.get("dim", DIM)), layers=int(a.get("layers", 12)),
                        heads=int(a.get("heads", 8)), ff_mult=int(a.get("ff_mult", 4)),
                        dropout=0.0)
    model.load_state_dict(ck["model"], strict=False)
    model.to(device).eval()
    return model


def main(argv=None) -> int:
    a = parse_args(argv)
    device = torch.device(a.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(32, torch.get_num_threads())))
    out_root = Path(a.out_dir); out_root.mkdir(parents=True, exist_ok=True)
    lengths = {}
    if Path(a.chart_lengths).exists():
        df = pd.read_parquet(a.chart_lengths)
        if "n_frames" in df.columns:
            lengths = {int(k): int(v) for k, v in df.groupby("beatmap_id")["n_frames"].max().items()}
    model = load_backbone(a.ckpt, device)
    for split in [s.strip() for s in a.splits.split(",") if s.strip()]:
        cache = CoreCache(a.core_cache, split)
        ids = [int(x) for x in cache.chart_ids]
        if a.limit_charts:
            ids = ids[: a.limit_charts]
        rows = []
        t0 = time.time()
        for ci, bid in enumerate(ids):
            nf = lengths.get(int(bid), 0)
            if nf <= 0:
                a0, b0 = cache.offsets[int(bid)]
                n_cores = int(cache._ci[a0:b0].max()) + 1
            else:
                n_cores = cores_from_frames(nf)
            h, p = cache.chart(int(bid), n_cores)
            P = float(p.sum())
            hbar = (h * p[:, None]).sum(0) / P if P > 0 else np.zeros(DIM, np.float32)
            cls_list = []
            tail_list = []
            for start, length in segment_bounds(n_cores, 1024):
                hh = torch.from_numpy(h[start:start + length]).float().unsqueeze(0).to(device)
                pp = torch.from_numpy(p[start:start + length]).float().unsqueeze(0).to(device)
                mask = torch.zeros_like(pp, dtype=torch.bool)
                pad = torch.zeros_like(pp, dtype=torch.bool)
                pos = torch.arange(start, start + length, dtype=torch.float32,
                                   device=device).unsqueeze(0)
                with torch.no_grad():
                    _rec, core, cls = model(hh, pp, mask, pad, pos, causal=False)
                cls_list.append(cls[0].float().cpu().numpy())
                # tail = last position of this segment (the chart tail for the
                # final segment; long charts are read at the last segment's tail)
                tail_list.append(core[0, -1].float().cpu().numpy())
            cls = np.mean(np.stack(cls_list, 0), 0).astype(np.float32) if cls_list else np.zeros(DIM, np.float32)
            tail = tail_list[-1].astype(np.float32) if tail_list else np.zeros(DIM, np.float32)
            rows.append({
                "beatmap_id": int(bid),
                "cls": cls.tolist(),
                "tail": tail.tolist(),
                "hbar": np.asarray(hbar, np.float32).tolist(),
                "log_seconds": float(np.log1p(nf / 100.0)) if nf else 0.0,
                "log_notes": float(np.log1p(P)),
                "empty_frac": float((p <= 0).mean()) if n_cores else 0.0,
                "n_cores": int(n_cores),
            })
            if a.log_every and ((ci + 1) % a.log_every == 0 or ci + 1 == len(ids)):
                print(f"[tail] {split} {ci+1}/{len(ids)} {time.time()-t0:.1f}s", flush=True)
        d = out_root / split; d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(d / "charts.parquet", index=False)
        (d / "manifest.json").write_text(json.dumps({
            "split": split, "n_charts": len(rows), "causal_cls": False,
            "has_hbar": True, "elapsed_sec": round(time.time() - t0, 1),
        }, indent=1) + "\n")
        print(f"[tail] {split} done {len(rows)} charts", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
