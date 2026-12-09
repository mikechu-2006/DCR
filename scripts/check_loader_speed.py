#!/usr/bin/env python3
"""Measure the plan's data pipeline in isolation (no GPU model).

Reports per-micro-batch time, segment/token throughput and the main process RSS
for a fixed number of batches at a given --num-workers.  Used to decide how much
of the training step is data loading on a memory-tight, shared host.
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.config import load_config  # noqa: E402

import pretrain_full_chart_radius as P  # noqa: E402


def mem_available_gib() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return -1.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path,
                    default=ROOT / "data/processed/full_chart_rate_segments.parquet")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--cache-entries", type=int, default=256)
    args = ap.parse_args()

    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])
    plan = pd.read_parquet(args.plan)
    rows = plan[plan.epoch == args.epoch].reset_index(drop=True)
    ds = P.SegDataset(rows, spec, frame_hz, sigma_ms,
                      rate_osu_dir=ROOT / "data/osu_rate",
                      max_entries=args.cache_entries)
    gen = torch.Generator()
    gen.manual_seed(0)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers,
                        collate_fn=P.collate, drop_last=False,
                        persistent_workers=False, generator=gen)
    avail0 = mem_available_gib()
    t0 = time.time()
    segs = toks = padded = 0
    n = 0
    for batch in loader:
        segs += int(batch["x"].size(0))
        toks += int(batch["valid_len"].sum())
        padded += int(batch["max_tokens"]) * int(batch["x"].size(0))
        n += 1
        if n >= args.batches:
            break
    dt = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"[loader] workers={args.num_workers} batches={n} secs={dt:.2f} "
          f"sec_per_batch={dt / max(1, n):.3f} segs_per_s={segs / dt:.1f} "
          f"valid_tok_per_s={toks / dt:.0f} padded_ratio={padded / max(1, toks):.3f}")
    print(f"[loader] main_maxrss_gib={rss:.2f} mem_available_gib={avail0:.1f}->{mem_available_gib():.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
