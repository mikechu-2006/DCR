#!/usr/bin/env python3
"""Build equal-length full-chart segment manifest for raw-token pretraining.

For every chart in the fixed180 split table:
  1. parse the .osu at 100 Hz;
  2. trim sparse head/tail bins (5 s bins, 15 s smoothing, 30% of max density);
  3. split the retained span into ceil(T/420) equal pieces (<=21k tokens);
  4. assign train charts to pretrain-fit / pretrain-val by a stable hash.

Output columns: beatmap_id, split, pretrain_split, segment_idx, n_segments,
start_frame, end_frame, n_frames, n_tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.charts import ChartStore, parse_chart  # noqa: E402
from dcr.full_chart_data import equal_segments, trim_bounds  # noqa: E402


def stable_val(beatmap_id: int, frac: float) -> bool:
    h = hashlib.md5(str(int(beatmap_id)).encode()).hexdigest()
    return (int(h[:8], 16) % 10000) < int(round(frac * 10000))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--osu-dir", type=Path, default=ROOT / "data/osu_cache")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--max-sec", type=float, default=420.0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--limit-charts", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.split_table, columns=["beatmap_id", "split"])
    per = (df.drop_duplicates("beatmap_id")
           .set_index("beatmap_id")["split"].to_dict())
    ids = sorted(int(b) for b in per)
    if args.limit_charts:
        ids = ids[: args.limit_charts]
    store = ChartStore(args.osu_dir, ids=ids)
    missing = [int(b) for b in ids if int(b) not in store.paths]
    if missing:
        print(f"[manifest] WARNING missing {len(missing)} .osu; first={missing[:5]}", flush=True)

    rows = []
    t0 = time.time()
    done = 0
    for bid in ids:
        if int(bid) not in store.paths:
            continue
        try:
            events, n_frames = parse_chart(str(store.path(int(bid))), args.frame_hz)
        except Exception as exc:
            print(f"[manifest] skip {bid}: {exc!r}", flush=True)
            continue
        if n_frames <= 0:
            continue
        start, end = trim_bounds(events, n_frames, args.frame_hz,
                                 bin_sec=5.0, smooth_bins=3, sparse_frac=0.30)
        segs = equal_segments(start, end, max_sec=args.max_sec)
        split = str(per[int(bid)])
        p_split = "none"
        if split == "train":
            p_split = "val" if stable_val(int(bid), args.val_frac) else "fit"
        for j, (s, e) in enumerate(segs):
            sf = int(round(s * args.frame_hz))
            ef = int(round(e * args.frame_hz))
            ef = min(int(n_frames), max(sf + 2, ef))
            nt = int(math.ceil((ef - sf) / 2.0))
            rows.append({
                "beatmap_id": int(bid), "split": split,
                "pretrain_split": p_split, "segment_idx": int(j),
                "n_segments": int(len(segs)),
                "start_frame": int(sf), "end_frame": int(ef),
                "n_frames": int(n_frames), "n_tokens": int(nt),
            })
        done += 1
        if done % 1000 == 0:
            print(f"[manifest] {done}/{len(ids)} charts, {len(rows)} segs, "
                  f"{time.time()-t0:.0f}s", flush=True)

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(f"[manifest] wrote {args.out} rows={len(out)} charts={out.beatmap_id.nunique()} "
          f"tokens={out.n_tokens.sum()/1e6:.3f}M segs={len(out)} "
          f"pretrain={out.pretrain_split.value_counts().to_dict()} "
          f"time={time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
