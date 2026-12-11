#!/usr/bin/env python3
"""Prepare the fixed-180 chart bodies and tables required for checkpoint replay."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

from report_chart_cache import audit, restore
from reproduce_report import (
    BASELINE_COLUMNS, ROOT, SCORES, SPLIT, comparison_inputs, export_records, read_records,
)

PREPARED_DIR = ROOT / "runs/report-data"
CHART_MANIFEST = ROOT / "manifests/report_charts.csv.gz"


def evaluation_split(output, dump_dir):
    """Run the existing SQL download, deduplication and fixed-180 preprocessing."""
    processed = output / "processed"
    env = dict(os.environ, DCR_PYTHON=sys.executable, DCR_PROCESSED_DIR=str(processed),
               DCR_DUMP_DIR=str(dump_dir), DCR_REUSE_STEP0="0")
    for stage in ("download", "data"):
        subprocess.run(["bash", str(ROOT / "scripts/reproduce_training.sh"), stage],
                       cwd=ROOT, env=env, check=True)
    return processed / "step1_h4c_fixed180_a995_split.parquet"


def verify_chart_bodies(manifest, osu_dir):
    missing, revised = audit(manifest, osu_dir)
    if missing or revised:
        raise ValueError(f"{len(missing)} missing chart bodies and {len(revised)} checksum mismatches")


def prepare_chart_bodies(manifest, osu_dir, output, archives, offline):
    osu_dir.mkdir(parents=True, exist_ok=True)
    missing, revised = audit(manifest, osu_dir)
    if archives:
        pending = defaultdict(list)
        for beatmap_id, checksum in missing + revised:
            pending[checksum].append(beatmap_id)
        for archive in archives:
            if pending:
                restore(archive, pending, osu_dir)
        missing, revised = audit(manifest, osu_dir)

    if not offline and missing:
        fetch_list = output / "fetch_charts.csv"
        pd.DataFrame(missing, columns=manifest.columns).to_csv(fetch_list, index=False)
        subprocess.run([
            sys.executable, str(ROOT / "scripts/step0d_fetch_osu.py"),
            "--ids-file", str(fetch_list), "--out-dir", str(osu_dir),
            "--state", str(output / "chart_fetch.json"),
        ], check=True)
        missing, revised = audit(manifest, osu_dir)

    unresolved = output / "unresolved_charts.csv"
    pd.DataFrame(missing + revised, columns=manifest.columns).to_csv(unresolved, index=False)
    if missing or revised:
        raise SystemExit(
            f"{len(missing)} chart bodies missing, {len(revised)} with a different checksum. "
            f"See {unresolved}. Re-run with --chart-archive to recover historical revisions."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--osu-dir", type=Path, help="Reuse a chart cache (default: OUT_DIR/osu)")
    parser.add_argument("--offline", action="store_true", help="Use local chart files and archives only")
    parser.add_argument("--chart-archive", type=Path, action="append", default=[],
                        help="Restore pinned chart bodies from a local osu! files tar archive; repeatable")
    score_source = parser.add_mutually_exclusive_group()
    score_source.add_argument("--from-score-dumps", action="store_true",
                              help="Download and preprocess the six official SQL score snapshots")
    score_source.add_argument("--score-split", type=Path,
                              help="Use a previously rebuilt fixed-180 split Parquet")
    parser.add_argument("--dump-dir", type=Path, help="Directory for official score archives and extracted SQL")
    args = parser.parse_args()
    if args.offline and args.from_score_dumps:
        parser.error("--offline can reuse a prepared score split with --score-split")
    if args.dump_dir and not args.from_score_dumps:
        parser.error("--dump-dir requires --from-score-dumps")
    if args.score_split and args.score_split.suffix != ".parquet":
        parser.error("--score-split requires a fixed-180 split Parquet")

    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    osu_dir = args.osu_dir or output / "osu"

    baselines = pd.read_csv(SCORES, usecols=BASELINE_COLUMNS, float_precision="round_trip")
    ids = set(baselines.beatmap_id)
    manifest = pd.read_csv(CHART_MANIFEST, usecols=["beatmap_id", "checksum"])
    manifest = manifest.loc[manifest.beatmap_id.isin(ids)]
    if set(manifest.beatmap_id) != ids or not manifest.beatmap_id.is_unique:
        raise ValueError("The pinned chart manifest must cover every evaluation chart exactly once")
    prepare_chart_bodies(manifest, osu_dir, output, args.chart_archive, args.offline)

    split = args.score_split
    if args.from_score_dumps:
        dump_dir = (args.dump_dir or output / "raw").resolve()
        split = evaluation_split(output, dump_dir)
    source = read_records(split or SPLIT)
    _, _, _, coverage = comparison_inputs(source, baselines)

    records = output / "evaluation_records.csv.gz"
    if split:
        export_records(source, records)
    else:
        shutil.copyfile(SPLIT, records)
    baselines.to_csv(output / "baseline_scores.csv", index=False)
    manifest.to_csv(output / "charts.csv", index=False)
    print(f"Prepared {len(ids)} chart bodies in {osu_dir} and evaluation inputs in {output}.")
    print(f"Validation: {coverage['val']['charts']} charts. Test: {coverage['test']['pairs']:,} comparisons.")


if __name__ == "__main__":
    main()
