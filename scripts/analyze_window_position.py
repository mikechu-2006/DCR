#!/usr/bin/env python3
"""analyze_window_position -- early-vs-late window difficulty (Stage A head).

Measures the within-chart window-position effect of the frozen threshold-pooling
linear head on the 24-window mean-vector cache:

  d_window = w . h_window      (h_window = valid-frame mean of token states)
  density  = n_notes / (valid_frames / 100)

For each chart the valid windows are ordered by relative position
window_idx / (n_windows-1); we report 5 position buckets and the per-chart
"last quarter minus first quarter" difference of d and density, by split.

Caveats (also written to the JSON):
  * the 24-window cache stores the all-token mean, not the p_i-weighted mean of
    the scoring tokens; this is a window-level proxy for the per-token head;
  * long charts are only covered for their first 24 windows; their "position"
    is relative to the full chart length, and the tail is missing;
  * the CI is the normal approximation over charts, not a player-cluster
    bootstrap;
  * step1 loss is per (player, chart); per-window player ACC is not available
    here.

    python scripts/analyze_window_position.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.window_cache import WindowVectorStore  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w", default="results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/w_tp_d100_l0.001.npy")
    ap.add_argument("--window-cache", default="data/processed/h4c_a20d_window_vectors")
    ap.add_argument("--window-notes", default="data/processed/h4c_a20d_window_notes.parquet")
    ap.add_argument("--out-dir", default="results/d2v_e1_e3/h4c/a20d/threshold_probe/s1")
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--buckets", type=int, default=5)
    ap.add_argument("--min-windows", type=int, default=4)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w = np.load(args.w).astype(np.float32)
    store = WindowVectorStore.load(
        [Path(args.window_cache) / f"{s}.parquet" for s in ("train", "val", "test")],
        int(w.size), max_windows=args.max_windows)
    m = len(store.row)
    ids = np.empty(m, np.int64)
    for c, i in store.row.items():
        ids[i] = c
    notes = pd.read_parquet(args.window_notes)
    notes = notes[notes.window_idx < args.max_windows]
    nidx = {(int(b), int(wi)): (float(nn), float(vf), str(sp))
            for b, wi, nn, vf, sp in zip(notes.beatmap_id, notes.window_idx,
                                         notes.n_notes, notes.valid_frames, notes.split)}
    d_all = store.h @ w  # (M, max_windows)

    nb = int(args.buckets)
    buckets = np.zeros((nb, 3)); bcnt = np.zeros(nb)
    buck_long = np.zeros((nb, 3)); bcnt_l = np.zeros(nb)
    diffs = {"train": [], "val": [], "test": []}
    dens_diffs = {"train": [], "val": [], "test": []}
    long_d, long_den = [], []
    rows = []

    for i in range(m):
        cid = int(ids[i])
        n = min(int(store.n_windows[i]), args.max_windows)
        nall = int(store.n_windows_all[i])
        info = nidx.get((cid, 0))
        if info is None or n < args.min_windows:
            continue
        split = info[2]
        if not all((cid, j) in nidx for j in range(n)):
            continue
        valid = store.valid[i, :n]
        d = d_all[i, :n].astype(np.float64)[valid]
        dens = np.array([nidx[(cid, j)][0] / max(nidx[(cid, j)][1] / 100.0, 1e-6)
                         for j in range(n)])[valid]
        if d.size < args.min_windows:
            continue
        z = (d - d.mean()) / max(d.std(), 1e-9)
        q = max(1, d.size // 4)
        is_long = nall > args.max_windows
        rel = (np.arange(d.size) / max(nall - 1, 1)) if is_long else (np.arange(d.size) / max(d.size - 1, 1))
        if is_long:
            for k in range(nb):
                mm = (rel >= k / nb) & (rel < (k + 1) / nb + (1e-9 if k == nb - 1 else 0))
                if mm.any():
                    buck_long[k] += [z[mm].mean(), dens[mm].mean(), d[mm].mean()]
                    bcnt_l[k] += 1
            long_d.append(float(d[-q:].mean() - d[:q].mean()))
            long_den.append(float(dens[-q:].mean() - dens[:q].mean()))
        else:
            for k in range(nb):
                mm = (rel >= k / nb) & (rel < (k + 1) / nb + (1e-9 if k == nb - 1 else 0))
                if mm.any():
                    buckets[k] += [z[mm].mean(), dens[mm].mean(), d[mm].mean()]
                    bcnt[k] += 1
            diffs[split].append(float(d[-q:].mean() - d[:q].mean()))
            dens_diffs[split].append(float(dens[-q:].mean() - dens[:q].mean()))
        rows.append({
            "beatmap_id": cid, "split": split, "n_windows": n,
            "n_windows_all": nall, "is_long": bool(is_long),
            "d_early": float(d[:q].mean()), "d_late": float(d[-q:].mean()),
            "diff_d": float(d[-q:].mean() - d[:q].mean()),
            "z_early": float(z[:q].mean()), "z_late": float(z[-q:].mean()),
            "diff_z": float(z[-q:].mean() - z[:q].mean()),
            "density_early": float(dens[:q].mean()), "density_late": float(dens[-q:].mean()),
            "diff_density": float(dens[-q:].mean() - dens[:q].mean()),
        })

    def agg(a):
        a = np.asarray(a, dtype=np.float64)
        if a.size == 0:
            return None
        ci = 1.96 * a.std(ddof=1) / np.sqrt(a.size) if a.size > 1 else 0.0
        return {"mean": float(a.mean()), "ci95": [float(a.mean() - ci), float(a.mean() + ci)],
                "frac_positive": float((a > 0).mean()), "median": float(np.median(a)),
                "n": int(a.size)}

    out = {
        "method": "d_window = w . h_window on the 24-window mean-vector cache; "
                  "density = n_notes/(valid_frames/100); relative position = "
                  "window_idx/(n_windows-1) for short charts, /(n_windows_all-1) for long; "
                  "early/late = last quarter - first quarter of valid windows.",
        "w": str(args.w), "window_cache": str(args.window_cache),
        "window_notes": str(args.window_notes), "max_windows": int(args.max_windows),
        "caveats": [
            "window cache is the all-token valid-frame mean, not the p_i-weighted scoring-token mean",
            "long charts cover only the first 24 windows; tail missing",
            "CI is a normal approximation over charts, not player-cluster bootstrap",
            "step1 loss is per (player, chart); per-window player ACC is not available",
        ],
        "buckets_short": [
            {"lo": k / nb, "hi": (k + 1) / nb,
             "mean_z": float(buckets[k, 0] / bcnt[k]) if bcnt[k] else None,
             "mean_density": float(buckets[k, 1] / bcnt[k]) if bcnt[k] else None,
             "mean_d": float(buckets[k, 2] / bcnt[k]) if bcnt[k] else None,
             "n": int(bcnt[k])} for k in range(nb)],
        "buckets_long_first24": [
            {"lo": k / nb, "hi": (k + 1) / nb,
             "mean_z": float(buck_long[k, 0] / bcnt_l[k]) if bcnt_l[k] else None,
             "mean_density": float(buck_long[k, 1] / bcnt_l[k]) if bcnt_l[k] else None,
             "n": int(bcnt_l[k])} for k in range(nb)],
        "early_late": {s: {"d": agg(diffs[s]), "density": agg(dens_diffs[s])} for s in diffs},
        "long_first24_early_late": {"d": agg(long_d), "density": agg(long_den)},
        "n_charts": int(len(rows)), "n_long": int(sum(r["is_long"] for r in rows)),
    }
    pd.DataFrame(rows).to_parquet(out_dir / "window_position_per_chart.parquet", index=False)
    (out_dir / "window_position_effect.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n")

    lines = ["relative-position buckets (short charts, nall<=24):"]
    for b in out["buckets_short"]:
        if b["n"]:
            lines.append(f"  {b['lo']:.1f}-{b['hi']:.1f}: mean_z={b['mean_z']:+.4f} "
                         f"mean_density={b['mean_density']:.1f}/s mean_d={b['mean_d']:+.4f} n={b['n']}")
    lines.append("early-vs-late (last quarter - first quarter):")
    for s in ("train", "val", "test"):
        d = out["early_late"][s]["d"]; den = out["early_late"][s]["density"]
        if d:
            lines.append(f"  {s}: d_diff={d['mean']:+.4f} (95% {d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}) "
                         f"frac_d>0={d['frac_positive']:.3f} density_diff={den['mean']:+.1f}/s "
                         f"(95% {den['ci95'][0]:+.1f},{den['ci95'][1]:+.1f}) frac_den>0={den['frac_positive']:.3f} n={d['n']}")
    ld = out["long_first24_early_late"]["d"]; lden = out["long_first24_early_late"]["density"]
    if ld:
        lines.append(f"  long first-24: d_diff={ld['mean']:+.4f} frac_d>0={ld['frac_positive']:.3f} "
                     f"density_diff={lden['mean']:+.1f}/s frac_den>0={lden['frac_positive']:.3f} n={ld['n']}")
    lines.append("long charts, first 24 windows, position relative to full length:")
    for b in out["buckets_long_first24"]:
        if b["n"]:
            lines.append(f"  {b['lo']:.1f}-{b['hi']:.1f}: mean_z={b['mean_z']:+.4f} "
                         f"mean_density={b['mean_density']:.1f}/s n={b['n']}")
    text = "\n".join(lines) + "\n"
    (out_dir / "window_position_effect.txt").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
