#!/usr/bin/env python3
"""Run the report's Sunny and MinaCalc versions and join chart metadata."""

import argparse
from pathlib import Path
import re
import tempfile

import pandas as pd

from benchmark_signals import run_sunny
from step0h_minacalc_msd import LibBackend, parse_osu_mania

ROOT = Path(__file__).resolve().parents[1]
OD = re.compile(r"(?m)^OverallDifficulty:\s*(\d+(?:\.\d+)?)")
SPLIT = ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifests/report_charts.csv.gz")
    parser.add_argument("--osu-dir", type=Path, default=ROOT / "data/osu_cache")
    parser.add_argument("--lib", type=Path, default=ROOT / "external/minacalc-standalone/build/libminacalc.so")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    included = set(pd.read_csv(args.manifest).beatmap_id)
    ids = sorted(included.intersection(pd.read_parquet(args.split, columns=["beatmap_id"]).beatmap_id))
    if not ids:
        raise SystemExit("The split and chart manifest do not overlap.")
    paths = [args.osu_dir.resolve() / f"{beatmap_id}.osu" for beatmap_id in ids]
    spec = pd.DataFrame({"row_id": ids, "osu_path": [str(p) for p in paths]})
    with tempfile.TemporaryDirectory(prefix="dcr-sunny-") as tmp:
        sunny = run_sunny(spec, args.osu_dir, Path(tmp) / "input.jsonl")
    if "sunny_star" not in sunny or sunny.sunny_star.isna().any() or len(sunny) != len(ids):
        raise ValueError("Sunny failed on one or more selected charts")

    msd = LibBackend(str(args.lib.resolve()), 1.0, 0.93)
    if msd.version != 505:
        raise ValueError(f"Expected MinaCalc version 505, found {msd.version}")
    scores = []
    for beatmap_id, path in zip(ids, paths):
        body = path.read_text(encoding="utf-8-sig", errors="replace")
        key_count, rows, taps, holds = parse_osu_mania(body)
        od = OD.search(body)
        if key_count != 4 or not rows or od is None:
            raise ValueError(f"Invalid 4K chart or missing difficulty metadata: {path}")
        scores.append((beatmap_id, msd.msd(rows)["overall"], taps + holds, float(od[1])))
    table = pd.DataFrame(scores, columns=["beatmap_id", "msd_overall", "n_notes", "od"])
    table = table.merge(
        sunny[["row_id", "sunny_star"]].rename(columns={"row_id": "beatmap_id"}),
        on="beatmap_id", validate="one_to_one",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)
    print(f"Wrote {len(table)} chart signals to {args.out}")


if __name__ == "__main__":
    main()
