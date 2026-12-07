#!/usr/bin/env python
"""Add the Franks et al. StepMania ONNX scores (Meatball adapter) to the P4 table.

The scores are produced by scripts/export_franks_meatball_scores.py; this script
only merges d_val + d_test into scores.parquet as the Franks column and patches
scores_meta.json (arms + coverage + external_stepmania block).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results/unified/full_p4_s1/scores.parquet"
META = ROOT / "results/unified/full_p4_s1/scores_meta.json"
ARM_DIR = "results/external_p4/franks_meatball/s1"


def main() -> None:
    d = ROOT / ARM_DIR
    val = pd.read_parquet(d / "d_val.parquet")
    test = pd.read_parquet(d / "d_test.parquet")
    both = pd.concat([val, test], ignore_index=True)
    if both.beatmap_id.duplicated().any():
        raise SystemExit("duplicate beatmap_id across d_val/d_test")
    s = both.set_index("beatmap_id")["d"]
    base = pd.read_parquet(SCORES)
    base["Franks"] = base.beatmap_id.map(s)
    base.to_parquet(SCORES, index=False)
    print(f"Franks scored {base.Franks.notna().sum()} charts; scores shape={base.shape}")
    meta = json.loads(META.read_text())
    meta.setdefault("arms", {})["Franks"] = {
        "dir": ARM_DIR, "n_val_charts": len(val), "n_test_charts": len(test)}
    for split, n in (("train", 0), ("val", len(val)), ("test", len(test))):
        meta.setdefault("coverage_by_split", {}).setdefault(split, {})["Franks"] = n
    meta["external_stepmania"] = {
        "model": "external/meatball/regressor.onnx",
        "source": ("bjfranks/Meatball ONNX regressor, based on Franks et al. 2023, "
                   "Ordinal Regression for Difficulty Estimation of StepMania Levels"),
        "adapter": ("osu!mania 4K .osu -> 19-dim StepMania-style per-beat time series "
                    "(Meatball data_point layout), 8x60-beat windows, ONNX scalar; "
                    "beat 0 at first uninherited timing point, 1/48 snap, holds -> "
                    "HOLD_HEAD + TAIL"),
        "score_dir": ARM_DIR,
        "n_val_charts": len(val),
        "n_test_charts": len(test),
        "note": ("domain-shifted external model; calibrate beta on val as usual; "
                 "P4 NLL is ~log 2, so it is reported separately and excluded from "
                 "the clean content-only ranking"),
    }
    META.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(f"patched {META}")


if __name__ == "__main__":
    main()
