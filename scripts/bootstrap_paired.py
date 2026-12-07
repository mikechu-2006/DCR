#!/usr/bin/env python3
"""bootstrap_paired -- player-cluster paired bootstrap for the history arms.

Reads the per-chart scores written by probe_history_core.py (x_<arm>_<agg>_{val,test}.parquet),
fits beta per arm on val, and reports the test pair NLL plus the paired
difference against a reference arm with a player-cluster bootstrap CI.

Example:
  python scripts/bootstrap_paired.py --scores-dir results/.../history_core_scores/s1 \
    --split-table data/processed/step1_h4c_s1.parquet \
    --arms e0,e2,e2_shuffle --agg threshold --ref e0 --reps 2000 \
    --out results/.../history_core_scores/s1/paired.json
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
sys.path.insert(0, str(ROOT / "scripts"))

import probe_threshold_pool as ptp  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--arms", default="e0,e2,e2_shuffle")
    ap.add_argument("--agg", default="threshold")
    ap.add_argument("--ref", default="e0")
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def load_x(d: Path, arm: str, agg: str, split: str):
    p = d / ("x_%s_%s_%s.parquet" % (arm, agg, split))
    t = pd.read_parquet(p)
    return t.beatmap_id.to_numpy(np.int64), t.x.to_numpy(np.float64)


def pairs_with_player(tab, pos):
    ii, jj, yy, pp = [], [], [], []
    for k, (_, g) in enumerate(tab.groupby("player_id", sort=False)):
        idx = g.beatmap_id.map(pos).to_numpy(np.int64)
        lo = g["loss"].to_numpy(np.float64)
        tri = np.triu_indices(idx.size, 1)
        a, b = lo[tri[0]], lo[tri[1]]
        ii.append(idx[tri[0]]); jj.append(idx[tri[1]])
        yy.append(np.where(a < b, 1.0, np.where(a == b, 0.5, 0.0)))
        pp.append(np.full(len(tri[0]), k, np.int32))
    return (np.concatenate(ii), np.concatenate(jj),
            np.concatenate(yy), np.concatenate(pp))


def loss_pair(x, ia, ib, y, beta):
    u = beta * (x[ib] - x[ia])
    return np.logaddexp(0.0, u) - y * u


def cluster_boot(d, pp, reps, rng):
    P = int(pp.max()) + 1
    sizes = np.bincount(pp, minlength=P).astype(np.float64)
    sums = np.bincount(pp, weights=d, minlength=P)
    out = np.empty(reps)
    for r in range(reps):
        pick = rng.integers(0, P, size=P)
        out[r] = sums[pick].sum() / max(1.0, sizes[pick].sum())
    return out


def main(argv=None) -> int:
    a = parse_args(argv)
    d = Path(a.scores_dir)
    df = pd.read_parquet(a.split_table)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    out = {"agg": a.agg, "ref": a.ref, "arms": {}}
    rng = np.random.default_rng(a.seed)

    xs = {}
    for arm in arms:
        for split in (a.calib_split, a.test_split):
            bid, x = load_x(d, arm, a.agg, split)
            xs[(arm, split)] = (bid, x)
            print("[boot] %s %s: %d charts" % (arm, split, len(bid)), flush=True)

    def pairs(split, pos):
        tab = df[df.split == split]
        tab = tab[tab.beatmap_id.isin(set(pos))]
        return pairs_with_player(tab, pos)

    cal = {}
    for arm in arms:
        bid, x = xs[(arm, a.calib_split)]
        pos = {int(c): i for i, c in enumerate(bid)}
        ia, ib, y, pp = pairs(a.calib_split, pos)
        beta, _ = ptp.fit_beta(x, ia, ib, y)
        cal[arm] = {"beta": float(beta), "n_pairs": int(len(y))}
        print("[boot] %s beta=%.4f calib pairs=%d" % (arm, beta, len(y)), flush=True)

    test = {}
    for arm in arms:
        bid, x = xs[(arm, a.test_split)]
        pos = {int(c): i for i, c in enumerate(bid)}
        ia, ib, y, pp = pairs(a.test_split, pos)
        l = loss_pair(x, ia, ib, y, cal[arm]["beta"])
        test[arm] = {"loss": l, "player": pp, "nll": float(l.mean()),
                     "n_pairs": int(len(l)),
                     "n_players": int(pp.max()) + 1}
        print("[boot] %s test nll=%.6f pairs=%d" % (arm, l.mean(), len(l)), flush=True)

    ref = test[a.ref]
    for arm in arms:
        if arm == a.ref:
            continue
        cur = test[arm]
        if cur["n_pairs"] != ref["n_pairs"]:
            raise SystemExit("pair sets differ; rebuild with the same split table")
        delta = cur["loss"] - ref["loss"]
        bs = cluster_boot(delta, ref["player"], a.reps, rng)
        out["arms"][arm] = {
            "beta": cal[arm]["beta"],
            "test_nll": cur["nll"],
            "delta_vs_ref": float(delta.mean()),
            "delta_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "delta_se": float(bs.std(ddof=1)),
            "n_pairs": cur["n_pairs"],
            "n_players": cur["n_players"],
        }
        print("[boot] %s vs %s: %+.6f  CI [%+.6f, %+.6f]" %
              (arm, a.ref, delta.mean(), *np.percentile(bs, [2.5, 97.5])), flush=True)
    out["ref_nll"] = ref["nll"]
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print("[boot] -> %s" % a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
