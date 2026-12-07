#!/usr/bin/env python
"""Score H4c osu!mania charts with the Franks et al. StepMania model (Meatball ONNX).

The model is the ONNX regressor shipped with bjfranks/Meatball, based on
"Ordinal Regression for Difficulty Estimation of StepMania Levels" (Franks et
al., 2023).  It expects the 19-dim per-beat time series from the Meatball
notebook and returns a scalar (higher = harder).

osu!mania 4K is not StepMania, so this script is an explicit format adapter:
  * columns 0..3 map 1:1 to StepMania dance-single panels;
  * taps -> TAP, holds -> HOLD_HEAD + TAIL;
  * beat/time/BPM come from [TimingPoints] (uninherited points), with beat 0 at
    the first uninherited point;
  * the 19-dim layout and 8x60-beat window inference are copied from
    Meatball's data_point()/inference().

This is a domain-shifted external baseline, not a retrained model.  It never
uses test labels.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "external/meatball/regressor.onnx"
NOTE_LEVELS = [1, 2, 3, 4, 6, 8]


def get_note_level_encoding(beat: float) -> list[int]:
    for i, level in enumerate(NOTE_LEVELS):
        if (beat % 1 * level) % 1 < 1e-6:
            return [j + 1 for j in range(i + 1) if level % NOTE_LEVELS[j] == 0]
    return len(NOTE_LEVELS) + 1


def parse_osu(path: Path):
    mode = None
    circle_size = None
    timing = []
    objects = []
    section = None
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        if section == "General":
            m = re.match(r"Mode:\s*(\d+)", line)
            if m:
                mode = int(m.group(1))
        elif section == "Difficulty":
            m = re.match(r"CircleSize:\s*([0-9.]+)", line)
            if m:
                circle_size = float(m.group(1))
        elif section == "TimingPoints":
            parts = line.split(",")
            if len(parts) >= 2:
                try:
                    t = float(parts[0])
                    beat_len = float(parts[1])
                    uninherited = int(float(parts[6])) if len(parts) > 6 else 1
                except ValueError:
                    continue
                # Drop pathological "BPM" points (1e-50 ms/beat, 6e6 ms/beat,
                # or the 1 ms stop hacks) that overflow float32 features.
                if uninherited == 1 and 1.0 <= beat_len <= 60000.0:
                    timing.append((t, beat_len))
        elif section == "HitObjects":
            parts = line.split(",")
            if len(parts) < 5:
                continue
            try:
                x = int(float(parts[0]))
                t = float(parts[2])
                typ = int(parts[3])
            except ValueError:
                continue
            col = min(3, max(0, x // 128))
            if typ & 128:  # mania hold: objectParams = endTime:hitSample
                try:
                    end = float(parts[5].split(":")[0])
                except (IndexError, ValueError):
                    end = t
                if end > t:
                    objects.append((t, "HOLD_HEAD", col))
                    objects.append((end, "TAIL", col))
                else:
                    objects.append((t, "TAP", col))
            elif typ & 1:
                objects.append((t, "TAP", col))
    timing.sort()
    # deduplicate identical timing points
    dedup = []
    for t, bl in timing:
        if not dedup or t != dedup[-1][0]:
            dedup.append((t, bl))
    return mode, circle_size, dedup, objects


def timing_segments(timing: list[tuple[float, float]]):
    """(start_ms, beat_length_ms, beat_at_start) with beat 0 at timing[0]."""
    segs = []
    for i, (t, bl) in enumerate(timing):
        if i == 0:
            beat = 0.0
        else:
            pt, pbl, pbeat = segs[-1]
            beat = pbeat + (t - pt) / pbl
        segs.append((t, bl, beat))
    return segs


def beat_bpm(t_ms: float, segs: list[tuple[float, float, float]]) -> tuple[float, float]:
    if not segs:
        return 0.0, 120.0
    idx = 0
    for i, (t, _, _) in enumerate(segs):
        if t <= t_ms:
            idx = i
        else:
            break
    t0, bl, beat0 = segs[idx]
    bpm = 60000.0 / bl
    if not math.isfinite(bpm) or bpm <= 0:
        bpm = 120.0
    return beat0 + (t_ms - t0) / bl, min(bpm, 60000.0)


def build_features(events: list[tuple[float, str, int]],
                   segs: list[tuple[float, float, float]]) -> np.ndarray | None:
    if not events:
        return None
    events = sorted(events, key=lambda e: (e[0], {"TAIL": 0, "TAP": 1, "HOLD_HEAD": 2}[e[1]], e[2]))
    times = sorted({e[0] for e in events})
    n_beats = len(times)
    if n_beats < 1:
        return None
    first_s = times[0] / 1000.0
    last_s = times[-1] / 1000.0
    song_duration = max(last_s - first_s, 1e-6)
    last_time_s = first_s - 0.25
    ongoing = np.zeros(4, dtype=np.float32)
    data = []
    last_t = None
    note_count = 0
    for t, typ, col in events:
        if t != last_t:
            if data:
                data[-1][15:19] += ongoing
            data.append(np.zeros(19, dtype=np.float32))
            note_count += 1
            last_t = t
            beat, bpm = beat_bpm(t, segs)
            time_s = t / 1000.0
            data[-1][0] = bpm / 240.0
            data[-1][8] = note_count / n_beats
            data[-1][9] = time_s / song_duration
            data[-1][10] = min((time_s - last_time_s) * 4.0, 8.0)
            last_time_s = time_s
            # osu! timestamps are integer ms; snap to 1/48 beat so that the
            # StepMania-style note-level encoding does not fall back on rounding.
            beat_snap = round(beat * 48.0) / 48.0
            data[-1][get_note_level_encoding(beat_snap)] = 1.0
        if typ == "TAP":
            data[-1][11 + col] = 1.0
        elif typ == "HOLD_HEAD":
            data[-1][11 + col] = 1.0
            ongoing[col] = 1.0
        elif typ == "TAIL":
            data[-1][15 + col] = 1.0
            ongoing[col] = 0.0
    data[-1][15:19] += ongoing
    return np.vstack(data).T.astype(np.float32)


def inference(session, x: np.ndarray) -> float:
    if x.shape[1] < 60:
        x = np.pad(x, ((0, 0), (0, 60 - x.shape[1])))
    windows = []
    span = x.shape[1] - 60
    for i in range(8):
        idx = int(i * span / 8)
        windows.append(x[:, idx:idx + 60])
    batch = np.stack(windows)[None, :].astype(np.float32)  # (1, 8, 19, 60)
    out = session.run(None, {session.get_inputs()[0].name: batch})[0]
    return float(np.asarray(out).reshape(-1)[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-table", default="data/processed/step1_h4c_s1.parquet")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out-dir", default="results/external_p4/franks_meatball/s1")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import onnxruntime as ort
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    print("[franks] input", session.get_inputs()[0].name, session.get_inputs()[0].shape)
    df = pd.read_parquet(args.split_table)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_scores = []
    coverage = {}
    for split in args.splits.split(","):
        ids = sorted(df[df.split == split].beatmap_id.unique().tolist())
        if args.limit:
            ids = ids[:args.limit]
        rows = []
        skipped = []
        for n, bid in enumerate(ids, 1):
            path = Path(args.osu_dir) / f"{int(bid)}.osu"
            try:
                mode, cs, timing, objects = parse_osu(path)
            except Exception as exc:
                skipped.append((int(bid), f"parse:{exc}"))
                continue
            if mode != 3 or cs is None or int(cs) != 4:
                skipped.append((int(bid), f"mode={mode},cs={cs}"))
                continue
            feats = build_features(objects, timing_segments(timing))
            if feats is None or not np.isfinite(feats).all():
                skipped.append((int(bid), "no-features"))
                continue
            try:
                d = inference(session, feats)
            except Exception as exc:
                skipped.append((int(bid), f"infer:{exc}"))
                continue
            if not math.isfinite(d):
                skipped.append((int(bid), "non-finite-d"))
                continue
            rows.append((int(bid), float(d)))
            if n % 100 == 0:
                print(f"[franks] {split} {n}/{len(ids)} scored={len(rows)} skipped={len(skipped)}")
        out = pd.DataFrame(rows, columns=["beatmap_id", "d"])
        out.to_parquet(out_dir / f"d_{split}.parquet", index=False)
        all_scores.append(out)
        coverage[split] = {
            "n_charts": len(ids),
            "n_scored": len(rows),
            "n_skipped": len(skipped),
            "skipped": skipped[:50],
            "skipped_total": len(skipped),
        }
        print(f"[franks] {split}: {len(rows)}/{len(ids)} scored, {len(skipped)} skipped")
    combined = pd.concat(all_scores, ignore_index=True).drop_duplicates("beatmap_id")
    combined.to_parquet(out_dir / "scores.parquet", index=False)
    (out_dir / "coverage.json").write_text(json.dumps(coverage, indent=1, ensure_ascii=False) + "\n")
    meta = {
        "model": str(args.model),
        "source": "bjfranks/Meatball regressor.onnx, based on Franks et al. 2023 (StepMania ordinal regression)",
        "adapter": "osu!mania 4K .osu -> 19-dim StepMania-style per-beat time series; Meatball window inference",
        "split_table": args.split_table,
        "splits": args.splits,
        "coverage": coverage,
        "note": "domain-shifted external baseline; no test labels used",
    }
    (out_dir / "score_metrics.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(meta, indent=1, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
