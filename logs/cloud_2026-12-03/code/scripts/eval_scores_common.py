#!/usr/bin/env python
"""Evaluate per-chart score tables on the same fixed180 pair set.

Each --score is NAME=VALPATH,TESTPATH (or NAME=PATH for a table covering both).
The evaluator takes, per split, the intersection of all arms' chart sets, builds
the same record-weighted within-player pairs, fits beta on val, freezes it, and
reports pair/record/macro NLL plus Spearman.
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

from fit_core_readout import pair_arrays, fit_beta, metrics  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-table", default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--score", action="append", required=True, help="NAME=VALPATH,TESTPATH")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def load_score(path: str):
    d = pd.read_parquet(path)
    if "x" not in d.columns:
        if "score" in d.columns:
            d = d.rename(columns={"score": "x"})
        else:
            raise SystemExit(f"{path}: need x or score column")
    d = d[["beatmap_id", "x"]].dropna().drop_duplicates("beatmap_id")
    d["beatmap_id"] = d["beatmap_id"].astype(np.int64)
    return d.set_index("beatmap_id")["x"]


def main(argv=None) -> int:
    args = parse_args(argv)
    split_df = pd.read_parquet(args.split_table)
    scores = {}
    for item in args.score:
        name, paths = item.split("=", 1)
        if "," in paths:
            vp, tp = paths.split(",", 1)
        else:
            vp = tp = paths
        scores[name] = {"val": load_score(vp), "test": load_score(tp)}
    out = {"arms": {}}
    betas = {}
    for split in ("val", "test"):
        common = None
        for name in scores:
            ids = set(int(x) for x in scores[name][split].index)
            common = ids if common is None else (common & ids)
        common = sorted(common or [])
        if not common:
            raise SystemExit(f"empty common chart set for {split}")
        index = {b: i for i, b in enumerate(common)}
        tab = split_df[split_df.split == split]
        ia, ib, y, w, pp = pair_arrays(tab, index, 0, args.seed)
        out.setdefault("pairs", {})[split] = int(len(y))
        out.setdefault("n_common_charts", {})[split] = len(common)
        for name, s in scores.items():
            x = s[split].reindex(common).to_numpy(np.float32)
            if split == "val":
                beta, _ = fit_beta(x, ia, ib, y, w)
                betas[name] = float(beta)
            else:
                beta = betas[name]
            m = metrics(x, ia, ib, y, w, pp, beta)
            out["arms"].setdefault(name, {})[split] = m
            out["arms"][name]["beta"] = float(beta)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
