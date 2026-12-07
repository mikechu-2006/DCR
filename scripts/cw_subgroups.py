#!/usr/bin/env python3
"""Long/short chart subgroups for the hierarchical cross-window arms (plan §7).

Cross-window attention is supposed to matter most on long charts, where the
mean-pooled arms collapse many windows into one vector and lose "is the hard
section at the start, the end, or everywhere".  This driver re-runs the official
metric engine (scripts/rank_metric_suite.py, imported, not reimplemented) on
chart-length subgroups of the same H4c s1 split:

    all      every test chart                       (must reproduce the main table)
    lt60s    hit_length <  60 s   (1-3 windows)
    ge180s   hit_length >= 180 s  (>12 windows)
    gt384s   hit_length >  384 s  (beyond the 24-window / 6.4 min cap)

Chart length is hit_length (seconds) from data/processed/beatmap_meta_full.csv,
the same column the ext5 log_length feature uses.  beta is refitted on the val
rows of the same subgroup (the engine does that), so within a row the protocol
is unchanged; group levels are not meant to be compared across subgroups.

    python scripts/cw_subgroups.py --scores results/unified/full_p4_s1/scores_cw.parquet \
        --methods C,D,B,B_ext --out-dir results/unified/full_p4_s1/subgroups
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

import rank_metric_suite as suite  # noqa: E402

SUBGROUPS = {
    "all": None,
    "lt60s": ("lt", 60.0),
    "ge180s": ("ge", 180.0),
    "gt384s": ("gt", 384.0),
}
OPS = {
    "lt": lambda v, t: v < t,
    "ge": lambda v, t: v >= t,
    "gt": lambda v, t: v > t,
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_s1.parquet")
    ap.add_argument("--meta", type=Path,
                    default=ROOT / "data/processed/beatmap_meta_full.csv")
    ap.add_argument("--methods", default="",
                    help="comma list of score columns (default: every column)")
    ap.add_argument("--subgroups", default="all,lt60s,ge180s,gt384s")
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--calib-pairs", type=int, default=5_000_000)
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    scores = pd.read_parquet(args.scores)
    wanted = [c for c in args.methods.split(",") if c] or \
        [c for c in scores.columns if c != "beatmap_id"]
    missing = [c for c in wanted if c not in scores.columns]
    if missing:
        raise SystemExit("missing score columns: %s" % missing)
    scores = scores[["beatmap_id"] + wanted]
    scores_path = args.out_dir / "scores_subgroups.parquet"
    scores.to_parquet(scores_path, index=False)

    meta = pd.read_csv(args.meta, usecols=["beatmap_id", "hit_length"])
    meta = meta.drop_duplicates("beatmap_id").set_index("beatmap_id")["hit_length"]
    split = pd.read_parquet(args.split_table,
                            columns=["player_id", "beatmap_id", "loss", "split"])

    rows = []
    for name in [s for s in args.subgroups.split(",") if s]:
        rule = SUBGROUPS[name]
        if rule is None:
            frame = split
        else:
            op, thr = rule
            ok = meta.reindex(split["beatmap_id"].to_numpy())
            keep = OPS[op](ok.to_numpy(np.float64), thr)
            frame = split[keep].copy()
        path = args.out_dir / ("split_%s.parquet" % name)
        frame.to_parquet(path, index=False)
        out_json = args.out_dir / ("metrics_%s.json" % name)
        out_csv = args.out_dir / ("metrics_%s.csv" % name)
        suite.main([
            "--split-table", str(path), "--scores", str(scores_path),
            "--calib-split", args.calib_split, "--test-split", args.test_split,
            "--out", str(out_json), "--out-csv", str(out_csv),
            "--calib-pairs", str(args.calib_pairs),
        ])
        d = json.loads(out_json.read_text())
        for method in wanted:
            m = d["methods"][method]
            cov = m["coverage"]
            rows.append({
                "subgroup": name, "method": method,
                "pair_nll": m["pair"]["nll"], "record_nll": m["record"]["nll"],
                "macro_nll": m["macro"]["nll"],
                "beta_pair": m["pair"]["beta"],
                "spearman_lw": m["pair"]["spearman_lw"],
                "n_test_charts": cov["n_test_charts"],
                "n_scored_charts": cov["n_scored_test_charts"],
                "n_test_records": cov["n_test_records"],
                "n_test_players": cov["n_test_players"],
                "n_test_comparisons": cov["n_test_comparisons"],
            })
        print("[subgroups] %-8s charts=%d comparisons=%d"
              % (name, rows[-1]["n_scored_charts"], rows[-1]["n_test_comparisons"]),
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "subgroups.csv", index=False)
    pivot = out.pivot(index="method", columns="subgroup", values="pair_nll")
    order = [m for m in wanted]
    print()
    print("pair NLL by chart-length subgroup (lower is better)")
    print(pivot.reindex(order)[[c for c in SUBGROUPS if c in pivot.columns]]
          .round(5).to_string())
    print()
    print("spearman_lw by subgroup")
    print(out.pivot(index="method", columns="subgroup", values="spearman_lw")
          .reindex(order)[[c for c in SUBGROUPS if c in pivot.columns]]
          .round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
