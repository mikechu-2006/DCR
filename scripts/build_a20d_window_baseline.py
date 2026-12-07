#!/usr/bin/env python3
"""Build clean a20d window-24 chart embeddings with two pooling rules.

The stored h4c_a20d_window_vectors are per-16 s-window mean token
representations (one vector per window).  The original window24 content used a
valid-token-weighted mean over windows.  This script also computes the
judgement-weighted mean, using exact per-window judgement mass from the chart
events (tap 1.0; hold head/tail 0.5 each), so the a20d baseline can be compared
with the full-chart arms under both pooling rules.

Output emb_SPLIT.npz has z (judgement weighted), zmean (valid-token mean), plus
mass/token counts and a20d coverage metadata.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.charts import ChartStore, parse_chart  # noqa: E402
from dcr.full_chart_data import judgement_mass  # noqa: E402

FRAME_HZ = 100
WINDOW_FRAMES = 800


def normalise(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vectors-dir", type=Path,
                    default=ROOT / "data/processed/h4c_a20d_window_vectors")
    ap.add_argument("--notes", type=Path,
                    default=ROOT / "data/processed/h4c_a20d_window_notes.parquet")
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--baseline-parquet", type=Path,
                    default=ROOT / "data/processed/chart_content_d2v_a20d_full_window24.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    man = pd.read_parquet(args.manifest)
    notes_all = pd.read_parquet(args.notes, columns=[
        "beatmap_id", "window_idx", "valid_frames", "n_notes"])
    ref = pd.read_parquet(args.baseline_parquet).set_index("beatmap_id")

    for split in [x.strip() for x in args.splits.split(",") if x.strip()]:
        vec = pd.read_parquet(args.vectors_dir / (split + ".parquet"))
        notes = notes_all[notes_all.beatmap_id.isin(vec.beatmap_id.unique())]
        msub = man[man.split == split]
        man_ids = set(int(b) for b in msub.beatmap_id.unique())
        ids = sorted(set(int(b) for b in vec.beatmap_id.unique()) & man_ids)
        store = ChartStore(ROOT / "data/osu_cache", ids=ids)
        vec_by = {int(b): g.sort_values("window_idx")
                  for b, g in vec.groupby("beatmap_id")}
        notes_by = {int(b): g.sort_values("window_idx").set_index("window_idx")
                    for b, g in notes.groupby("beatmap_id")}
        man_by = {}
        for b, g in msub.groupby("beatmap_id"):
            man_by[int(b)] = (int(g.n_segments.iloc[0]), int(g.n_frames.iloc[0]))

        zj, zm, mass, ntok, covered, nwin = [], [], [], [], [], []
        cos_ref = []
        for bid in ids:
            ww = vec_by[bid]
            nn = notes_by[bid]
            events, n_frames = parse_chart(str(store.path(bid)), FRAME_HZ)
            dim = len(ww.h.iloc[0])
            hj = np.zeros(dim, np.float64)
            hm = np.zeros(dim, np.float64)
            mj = mv = 0.0
            cov = 0
            k = 0
            for _, r in ww.iterrows():
                wi = int(r.window_idx)
                if wi not in nn.index:
                    continue
                vf = int(nn.loc[wi, "valid_frames"])
                if vf <= 0:
                    continue
                start = WINDOW_FRAMES * wi
                end = start + vf
                nt = (vf + 1) // 2
                pm = float(judgement_mass(events, nt, start_frame=start,
                                          end_frame=end).sum())
                h = np.asarray(r.h, dtype=np.float64)
                hj += h * pm
                hm += h * nt
                mj += pm
                mv += nt
                cov += vf
                k += 1
            zj.append(normalise(hj / max(mj, 1e-9)))
            if bid in ref.index:
                rv = normalise(np.asarray(ref.loc[bid, "embedding"], np.float64))
                zm.append(rv)
                cos_ref.append(float(zm[-1] @ rv))
            else:
                zm.append(normalise(hm / max(mv, 1e-9)))
            mass.append(mj)
            ntok.append(mv)
            covered.append(cov)
            nwin.append(k)

        nseg = []
        nfram = []
        for b in ids:
            ns, nf = man_by.get(int(b), (-1, -1))
            nseg.append(ns)
            nfram.append(nf)

        payload = {
            "ids": np.asarray(ids, np.int64),
            "z": np.stack(zj).astype(np.float32),
            "zmean": np.stack(zm).astype(np.float32),
            "mass": np.asarray(mass, np.float32),
            "ntok": np.asarray(ntok, np.float32),
            "covered_frames": np.asarray(covered, np.int32),
            "n_windows": np.asarray(nwin, np.int16),
            "n_frames": np.asarray(nfram, np.int32),
            "n_segments": np.asarray(nseg, np.int16),
        }
        np.savez_compressed(args.out_dir / ("emb_" + split + ".npz"), **payload)
        msg = "wrote %s: charts=%d dim=%d" % (split, len(ids), dim)
        if cos_ref:
            c = np.asarray(cos_ref)
            msg += " ref_cos(min/mean/max)=%.6f/%.6f/%.6f" % (c.min(), c.mean(), c.max())
        print(msg, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
