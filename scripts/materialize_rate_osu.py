#!/usr/bin/env python3
"""Materialise the rate-shifted .osu corpus used by the L512 rate pretraining.

For every (beatmap_id, rate_pct) planned in data/processed/full_chart_rate_segments
with rate_pct != 100, the chart text is transformed with
dcr.rate_transform.at_rate -- a byte-identical copy of the routine the MMA
Reform plugin uses (the service itself cannot be imported on python 3.10) --
and written to <out-dir>/<rate_pct>/<beatmap_id>.osu.  1.0x always reads the
original data/osu_cache file, so the original-speed path is bit-identical to the
historical runs.

Each transformed file is re-parsed in the same worker and compared with the
planned segment frames: rows whose end_frame exceeds the transformed chart's
n_frames are clamped by the dataset and lose a token, which is reported here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from dcr.rate_transform import at_rate  # noqa: E402
from d2v_main.charts import ChartStore, parse_chart  # noqa: E402


def one(job: tuple) -> tuple:
    bid, rate_pct, src, dst, frame_hz = job
    try:
        raw = Path(src).read_bytes()
        blob, _ = at_rate(raw, int(rate_pct) / 100.0)
        tmp = dst + ".tmp"
        Path(tmp).write_bytes(blob)
        os.replace(tmp, dst)
        events, n_frames = parse_chart(dst, int(frame_hz))
        return (int(bid), int(rate_pct), int(n_frames), len(events), "")
    except Exception as exc:  # keep the run going, report the chart
        return (int(bid), int(rate_pct), -1, 0, repr(exc)[:200])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_rate_segments.parquet")
    ap.add_argument("--osu-dir", type=Path, default=ROOT / "data/osu_cache")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/osu_rate")
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-charts", type=int, default=0)
    ap.add_argument("--ids", type=str, default="",
                    help="comma-separated beatmap_ids to materialise (smoke tests)")
    args = ap.parse_args()

    plan = pd.read_parquet(args.manifest)
    need = (plan[plan.rate_pct != 100][["beatmap_id", "rate_pct"]]
            .drop_duplicates().sort_values(["rate_pct", "beatmap_id"]))
    ids = sorted(int(x) for x in plan.beatmap_id.unique())
    store = ChartStore(args.osu_dir, ids=ids)
    if args.ids:
        want = {int(x) for x in args.ids.split(",") if x.strip()}
        need = need[need.beatmap_id.isin(want)]
    if args.limit_charts:
        need = need.groupby("rate_pct", group_keys=False).head(args.limit_charts)
    jobs = []
    for bid, rate_pct in need.itertuples(index=False):
        dst = args.out_dir / str(int(rate_pct)) / f"{int(bid)}.osu"
        dst.parent.mkdir(parents=True, exist_ok=True)
        jobs.append((int(bid), int(rate_pct), str(store.path(int(bid))), str(dst),
                     int(args.frame_hz)))
    print(f"[rate-osu] {len(jobs)} chart/rate files to materialise "
          f"({need.rate_pct.value_counts().to_dict()})", flush=True)

    rows = []
    if args.workers <= 1:
        for i, job in enumerate(jobs, 1):
            rows.append(one(job))
            if i % 2000 == 0:
                print(f"[rate-osu] {i}/{len(jobs)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, res in enumerate(ex.map(one, jobs, chunksize=32), 1):
                rows.append(res)
                if i % 2000 == 0:
                    print(f"[rate-osu] {i}/{len(jobs)}", flush=True)

    frames = pd.DataFrame(rows, columns=["beatmap_id", "rate_pct", "n_frames",
                                         "n_notes", "error"])
    bad = frames[frames.error != ""]
    ok = frames[frames.error == ""]
    frames_path = args.out_dir / "rate_chart_frames.parquet"
    ok.drop(columns=["error"]).to_parquet(frames_path, index=False)

    merged = plan.merge(ok[["beatmap_id", "rate_pct", "n_frames"]],
                        on=["beatmap_id", "rate_pct"], how="left")
    rated = merged[merged.rate_pct != 100].copy()
    rated["clipped"] = rated.end_frame > rated.n_frames
    rated["lost_tokens"] = 0
    clip = rated[rated.clipped]
    if len(clip):
        # the dataset clamps end_frame to n_frames; recompute what it will see
        lost = ((clip.end_frame - clip.n_frames) / 2.0).apply(lambda v: max(0, int(round(v))))
        rated.loc[clip.index, "lost_tokens"] = lost.astype(int)

    summary = {
        "manifest": str(args.manifest),
        "out_dir": str(args.out_dir),
        "files": int(len(frames)),
        "failed": int(len(bad)),
        "failed_examples": bad.head(10).to_dict("records"),
        "planned_rows_rated": int(len(rated)),
        "planned_tokens_rated": int(rated.n_tokens.sum()),
        "clipped_rows": int(len(clip)),
        "clipped_by_rate": clip.rate_pct.value_counts().to_dict(),
        "lost_tokens_total": int(rated.lost_tokens.sum()),
        "lost_tokens_by_rate": (rated.groupby("rate_pct").lost_tokens.sum()
                                .astype(int).to_dict()),
        "max_tokens_planned": int(rated.n_tokens.max()),
        "frames_table": str(frames_path),
        "disk_hint": "1.0x rows read data/osu_cache directly",
    }
    (args.out_dir / "verify.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("[rate-osu] " + json.dumps({k: summary[k] for k in
          ("files", "failed", "planned_rows_rated", "clipped_rows",
           "lost_tokens_total", "max_tokens_planned")}))
    if len(bad):
        print(f"[rate-osu] WARNING {len(bad)} files failed; see verify.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
