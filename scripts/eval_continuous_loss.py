#!/usr/bin/env python3
"""eval_continuous_loss -- metrics and paired bootstrap for the continuous-loss arms.

Reads x_<arm>_<agg>_{val,test}.parquet from the experiment dir, builds a wide
score table, runs scripts/rank_metric_suite.py, and computes player-cluster
paired bootstrap deltas vs a reference arm (default b2).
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

import rank_metric_suite as rms  # noqa: E402
import probe_threshold_pool as ptp  # noqa: E402

ARM_AGG = {
    "b0": "mean", "t0": "mean", "t0h": "mean",
    "b2": "threshold", "t2": "threshold", "t2h": "threshold", "t2a": "threshold",
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--arms", default="b0,t0,t0h,b2,t2,t2h,t2a")
    ap.add_argument("--reference", default="b2")
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def load_scores(out_dir: Path, arms):
    frames = []
    charts = None
    for arm in arms:
        agg = ARM_AGG[arm]
        vs = pd.read_parquet(out_dir / ("x_%s_%s_val.parquet" % (arm, agg)))
        ts = pd.read_parquet(out_dir / ("x_%s_%s_test.parquet" % (arm, agg)))
        vs = vs.rename(columns={"x": arm})
        ts = ts.rename(columns={"x": arm})
        both = pd.concat([vs, ts], ignore_index=True)
        if both.beatmap_id.duplicated().any():
            # chart-disjoint split; if it ever overlaps, require identical scores
            g = both.groupby("beatmap_id")[arm].agg(["min", "max"])
            if not np.allclose(g["min"], g["max"]):
                raise SystemExit("arm %s: duplicate beatmap_id with different scores" % arm)
            both = both.drop_duplicates("beatmap_id")
        frames.append(both.set_index("beatmap_id"))
    scores = pd.concat(frames, axis=1).reset_index()
    return scores


def player_stats(test, scores, arms):
    """Per-player sum_nll and n_pairs for each arm, using the suite's pair beta."""
    pos = {int(b): i for i, b in enumerate(scores.beatmap_id.to_numpy())}
    betas = {}
    # betas are filled by the caller from metrics.json
    return pos


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    scores = load_scores(out_dir, arms)
    scores_path = out_dir / "scores_all.parquet"
    scores.to_parquet(scores_path, index=False)

    metrics_path = out_dir / "metrics.json"
    metrics_csv = out_dir / "metrics.csv"
    rms.main([
        "--split-table", str(args.split_table),
        "--scores", str(scores_path),
        "--calib-split", args.calib_split,
        "--test-split", args.test_split,
        "--out", str(metrics_path),
        "--out-csv", str(metrics_csv),
        "--beta1-diagnostic",
    ])
    metrics = json.loads(metrics_path.read_text())

    # ---- paired player-cluster bootstrap on the test split ----
    df = pd.read_parquet(args.split_table, columns=["player_id", "beatmap_id", "loss", "split"])
    test = df[df.split == args.test_split].copy()
    test = test[test.beatmap_id.isin(set(scores.beatmap_id))].copy()
    pos = {int(b): i for i, b in enumerate(scores.beatmap_id.to_numpy())}
    sc = {a: scores[a].to_numpy(np.float64) for a in arms}
    betas = {a: float(metrics["methods"][a]["pair"]["beta"]) for a in arms}

    players = []
    per = {a: {"pair": 0.0, "record": 0.0, "macro": 0.0,
               "npairs": 0.0, "nrec": 0.0, "nplayers": 0} for a in arms}
    for pid, g in test.groupby("player_id", sort=False):
        idx = g.beatmap_id.map(pos).to_numpy(np.int64)
        if idx.size < 2:
            continue
        i, j = np.triu_indices(idx.size, 1)
        li, lj = g.loss.to_numpy(np.float64)[i], g.loss.to_numpy(np.float64)[j]
        y = np.where(li < lj, 1.0, np.where(li == lj, 0.5, 0.0))
        npairs = float(y.size)
        nrec = float(idx.size)
        row = {"player": pid, "npairs": npairs, "nrec": nrec}
        for a in arms:
            dz = sc[a][idx[j]] - sc[a][idx[i]]
            nll = float(np.mean(np.logaddexp(0.0, betas[a] * dz) - y * betas[a] * dz))
            row[a + "_mean"] = nll
            row[a + "_npairs"] = npairs
            row[a + "_nrec"] = nrec
            per[a]["pair"] += nll * npairs
            per[a]["record"] += nll * nrec
            per[a]["macro"] += nll
            per[a]["npairs"] += npairs
            per[a]["nrec"] += nrec
            per[a]["nplayers"] += 1
        players.append(row)
    P = pd.DataFrame(players)
    n_players = len(P)
    for a in arms:
        per[a]["pair"] /= max(1e-12, per[a]["npairs"])
        per[a]["record"] /= max(1e-12, per[a]["nrec"])
        per[a]["macro"] /= max(1, per[a]["nplayers"])

    rng = np.random.default_rng(args.seed)
    boot = {a: {"pair": [], "record": [], "macro": []} for a in arms}
    cols_mean = {a: P[a + "_mean"].to_numpy(np.float64) for a in arms}
    cols_np = {a: P[a + "_npairs"].to_numpy(np.float64) for a in arms}
    cols_nr = {a: P[a + "_nrec"].to_numpy(np.float64) for a in arms}
    for _ in range(args.bootstrap):
        idx = rng.integers(0, n_players, n_players)
        for a in arms:
            m = cols_mean[a][idx]
            np_ = float(cols_np[a][idx].sum())
            nr = float(cols_nr[a][idx].sum())
            pair = float((m * cols_np[a][idx]).sum() / max(1e-12, np_))
            record = float((m * cols_nr[a][idx]).sum() / max(1e-12, nr))
            macro = float(np.mean(m))
            boot[a]["pair"].append(pair)
            boot[a]["record"].append(record)
            boot[a]["macro"].append(macro)

    ref = args.reference
    paired = {}
    for a in arms:
        if a == ref:
            continue
        paired[a] = {}
        for conv in ("pair", "record", "macro"):
            base = np.asarray(boot[ref][conv])
            alt = np.asarray(boot[a][conv])
            d = alt - base
            point = per[a][conv] - per[ref][conv]
            paired[a][conv] = {
                "delta": float(point),
                "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                "p_le_0": float(np.mean(d <= 0.0)),
                "n_boot": int(args.bootstrap),
            }

    summary = {
        "reference": ref,
        "n_test_players": int(n_players),
        "metrics": {
            a: {
                conv: metrics["methods"][a][conv]
                for conv in ("pair", "record", "macro")
            } for a in arms
        },
        "point": per,
        "paired_vs_ref": paired,
        "files": {
            "scores": str(scores_path),
            "metrics": str(metrics_path),
            "metrics_csv": str(metrics_csv),
        },
    }
    (out_dir / "paired.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({
        a: {"pair": per[a]["pair"], "record": per[a]["record"],
            "macro": per[a]["macro"]}
        for a in arms
    }, indent=1))
    print(json.dumps({"paired": paired}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
