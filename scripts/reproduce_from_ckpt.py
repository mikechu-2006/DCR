#!/usr/bin/env python3
"""Score the prepared charts with published DCR weights and write an evaluation CSV."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prepare_data import PREPARED_DIR, verify_chart_bodies
from reproduce_report import BASELINE_COLUMNS, MAIN_PREDICTIONS, ROOT
from score_hf_branch import score_branch

BRANCHES = (("ft16", "dcr_16", 16), ("ft60-selected", "dcr_60_selected", 60))


def replace_branch(table, column, predictions):
    score = predictions.set_index("beatmap_id").score
    if not score.index.is_unique or set(score.index) != set(table.beatmap_id):
        raise ValueError(f"{column}: incomplete or duplicate chart scores")
    joined = table.beatmap_id.map(score)
    if not np.isfinite(joined).all():
        raise ValueError(f"{column}: non-finite chart scores")
    table[column] = joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Local Hugging Face snapshot with manifest.json")
    parser.add_argument("--data-dir", type=Path, default=PREPARED_DIR, help="Output directory from prepare_data.py")
    parser.add_argument("--osu-dir", type=Path, help="Chart cache used in prepare_data.py (default: DATA_DIR/osu)")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda or cpu")
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/report-forward")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; install CUDA-enabled PyTorch or pass --device cpu")
    if args.batch_windows <= 0:
        parser.error("--batch-windows must be positive")

    baselines = args.data_dir / "baseline_scores.csv"
    manifest_path = args.data_dir / "charts.csv"
    if not baselines.is_file() or not manifest_path.is_file():
        parser.error(f"Run scripts/prepare_data.py --out-dir {args.data_dir} first")
    table = pd.read_csv(baselines, usecols=BASELINE_COLUMNS, float_precision="round_trip")
    ids = sorted(table.beatmap_id.unique())
    manifest = pd.read_csv(manifest_path, usecols=["beatmap_id", "checksum"])
    if not manifest.beatmap_id.is_unique or set(manifest.beatmap_id) != set(ids):
        parser.error("Prepared chart manifest and baseline table cover different chart IDs")
    osu_dir = args.osu_dir or args.data_dir / "osu"
    try:
        verify_chart_bodies(manifest, osu_dir)
    except ValueError as exc:
        parser.error(f"{exc}. Run prepare_data.py with the same chart cache.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for branch, column, window_sec in BRANCHES:
        predictions, info = score_branch(
            args.bundle, branch, osu_dir, ids, device,
            batch_windows=args.batch_windows, verify_manifest=True,
        )
        if info["window_sec"] != window_sec:
            raise ValueError(f"{branch}: expected {window_sec} s encoder windows")
        replace_branch(table, column, predictions)
        predictions.to_csv(args.out_dir / f"{branch}.csv", index=False)

    score_path = args.out_dir / "chart_scores.csv"
    table[BASELINE_COLUMNS + MAIN_PREDICTIONS].to_csv(score_path, index=False)
    print(f"Run CPU evaluation with --scores {score_path} "
          f"--split {args.data_dir / 'evaluation_records.csv.gz'}.")


if __name__ == "__main__":
    main()
