#!/usr/bin/env python3
"""build_window_note_counts -- per-window note (ACC-contribution) counts.

For every chart in a split table and every 16 s window of the DCR evaluation
protocol, count note onsets with t in [w*W, (w+1)*W).  In osu!mania each note
contributes one judgement to ACC, so a window's share of a chart's ACC is

    n_notes(w) / sum_w n_notes(w).

That share is the weight used by note-weighted pooling in
scripts/probe_pool_ablation.py.  The count is onset-only (a long note is one
object in dcr.cm3p_offline.parse_osu / OsuMania.n_notes), matching n_notes in
the rest of the repository.

Output: one row per (beatmap_id, window_idx), window_idx in 0..max_windows-1,
including trailing windows with zero notes so the table aligns with the
WindowVectorStore layout.

    python scripts/build_window_note_counts.py \
        --split-table data/processed/step1_h4c_s1.parquet \
        --out data/processed/h4c_a20d_window_notes.parquet --workers 8
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.charts import ChartStore, parse_chart  # noqa: E402


def _one(args):
    bid, path, window_frames, max_windows = args
    try:
        events, n_frames = parse_chart(str(path), 100)
    except Exception as exc:  # unparseable / non-4K: zero row, keep the id
        return int(bid), 0, np.zeros(max_windows, np.int32), 0, repr(exc)[:120]
    t = np.fromiter((e.t for e in events), dtype=np.int64, count=len(events))
    counts = np.zeros(max_windows, np.int32)
    if t.size:
        idx = t // window_frames
        idx = idx[(idx >= 0) & (idx < max_windows)]
        counts = np.bincount(idx, minlength=max_windows).astype(np.int32)
    return int(bid), int(n_frames), counts, int(t.size), ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-sec", type=float, default=16.0)
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-charts", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    df = pd.read_parquet(args.split_table, columns=["beatmap_id", args.split_col])
    df = df[df[args.split_col].isin(["train", "val", "test"])]
    # H4-style splits are chart-disjoint; if a table is not, keep the first split
    # so the table stays one row per chart.
    per_chart = (df.drop_duplicates("beatmap_id")
                 .set_index("beatmap_id")[args.split_col])
    ids = np.sort(per_chart.index.to_numpy(np.int64))
    if args.limit_charts:
        ids = ids[:args.limit_charts]
    store = ChartStore(args.osu_dir, ids=ids.tolist())
    missing = [int(b) for b in ids if int(b) not in store.paths]
    if missing:
        print("[notes] WARNING: %d charts have no .osu (e.g. %s)"
              % (len(missing), missing[:5]), flush=True)

    window_frames = int(round(args.window_sec * args.frame_hz))
    jobs = [(int(b), store.path(int(b)), window_frames, args.max_windows)
            for b in ids if int(b) in store.paths]
    print("[notes] charts=%d windows=%d workers=%d"
          % (len(jobs), args.max_windows, args.workers), flush=True)

    rows = []
    done = 0
    if args.workers <= 1:
        # Serial path: some sandboxes deny the POSIX semaphores that
        # ProcessPoolExecutor needs, and parsing is cheap enough anyway.
        pool = None
        results = map(_one, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers)
        results = pool.map(_one, jobs, chunksize=32)
    try:
        for bid, n_frames, counts, total, err in results:
            split = str(per_chart.loc[bid])
            valid = np.clip(n_frames - np.arange(args.max_windows) * window_frames,
                            0, window_frames).astype(np.int32)
            rows.append(pd.DataFrame({
                "beatmap_id": np.int64(bid),
                "split": split,
                "is_train": int(split == "train"),
                "is_val": int(split == "val"),
                "is_test": int(split == "test"),
                "window_idx": np.arange(args.max_windows, dtype=np.int16),
                "valid_frames": valid,
                "n_notes": counts,
                "n_notes_total": np.int32(total),
                "n_frames": np.int32(n_frames),
            }))
            if err:
                print("[notes] skip %d: %s" % (bid, err), flush=True)
            done += 1
            if done % 2000 == 0:
                print("[notes] %d/%d charts (%.0fs)" % (done, len(jobs),
                                                        time.time() - t0), flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    out = pd.concat(rows, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    n_missing_notes = int((out.groupby("beatmap_id").n_notes_total.first() == 0).sum())
    print("[notes] wrote %s rows=%d charts=%d zero-note charts=%d (%.0fs)"
          % (args.out, len(out), out.beatmap_id.nunique(), n_missing_notes,
             time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
