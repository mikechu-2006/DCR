#!/usr/bin/env python3
"""Rebuild the two main DCR predictors from chart files and published weights."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from report_chart_cache import audit, restore
from reproduce_report import ROOT, SCORES, SPLIT, evaluate_report, read_records
from score_hf_branch import score_branch

BRANCHES = {"ft16": ("dcr_16", 16), "ft60-selected": ("dcr_60_selected", 60)}
BASELINE_COLUMNS = ["beatmap_id", "split", "sunny", "msd", "star", "od", "log_duration", "log_n", "cm3p"]


def prepare_charts(ids, args):
    manifest = pd.read_csv(ROOT / "manifests/report_charts.csv.gz")
    manifest = manifest.loc[manifest.beatmap_id.isin(ids), ["beatmap_id", "checksum"]]
    if set(manifest.beatmap_id) != set(ids) or manifest.beatmap_id.duplicated().any():
        raise ValueError("The pinned chart manifest must cover each evaluation chart exactly once")

    args.osu_dir.mkdir(parents=True, exist_ok=True)
    missing, revised = audit(manifest, args.osu_dir)
    if args.chart_archive:
        pending = defaultdict(list)
        for beatmap_id, checksum in missing + revised:
            pending[checksum].append(beatmap_id)
        for archive in args.chart_archive:
            if pending:
                restore(archive, pending, args.osu_dir)
        missing, revised = audit(manifest, args.osu_dir)
    if args.fetch_charts and missing:
        fetch_list = args.out_dir / "fetch_charts.csv"
        pd.DataFrame(missing, columns=manifest.columns).to_csv(fetch_list, index=False)
        subprocess.run([
            sys.executable, str(ROOT / "scripts/step0d_fetch_osu.py"),
            "--ids-file", str(fetch_list), "--out-dir", str(args.osu_dir),
            "--state", str(args.out_dir / "chart_fetch.json"),
        ], check=True)
        missing, revised = audit(manifest, args.osu_dir)

    unresolved = args.out_dir / "unresolved_charts.csv"
    pd.DataFrame(missing + revised, columns=manifest.columns).to_csv(unresolved, index=False)
    if missing or revised:
        raise SystemExit(
            f"{len(missing)} chart bodies missing, {len(revised)} with a different checksum. "
            f"See {unresolved} and use --chart-archive to recover the pinned revisions."
        )
    print(f"Verified {len(ids)} chart bodies against the report manifest.", flush=True)


def replace_branch(table, reference, column, predictions):
    score = predictions.set_index("beatmap_id").score
    if not score.index.is_unique or set(score.index) != set(table.beatmap_id):
        raise ValueError(f"{column}: incomplete or duplicate chart scores")
    joined = table.beatmap_id.map(score)
    if not np.isfinite(joined).all():
        raise ValueError(f"{column}: non-finite chart scores")
    table[column] = joined
    return float(np.abs(joined - reference[column]).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Local Hugging Face snapshot with manifest.json")
    parser.add_argument("--osu-dir", type=Path, default=ROOT / "data/osu_cache")
    parser.add_argument("--fetch-charts", action="store_true", help="Fetch missing .osu bodies from osu!")
    parser.add_argument("--chart-archive", type=Path, action="append", help="Restore pinned bodies from an osu! files tar archive")
    parser.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda or cpu")
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/report-forward")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; install CUDA-enabled PyTorch or pass --device cpu")
    if args.batch_windows <= 0:
        parser.error("--batch-windows must be positive")

    reference = pd.read_csv(SCORES, float_precision="round_trip")
    table = reference[BASELINE_COLUMNS].copy()
    ids = sorted(table.beatmap_id.unique())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prepare_charts(ids, args)
    differences = {}
    for branch, (column, window_sec) in BRANCHES.items():
        predictions, info = score_branch(
            args.bundle, branch, args.osu_dir, ids, device,
            batch_windows=args.batch_windows, verify_manifest=True,
        )
        if info["window_sec"] != window_sec:
            raise ValueError(f"{branch}: expected {window_sec} s encoder windows")
        differences[branch] = replace_branch(table, reference, column, predictions)
        predictions.to_csv(args.out_dir / f"{branch}.csv", index=False)
        print(f"{branch} max absolute score difference: {differences[branch]:.6g}", flush=True)

    table.to_csv(args.out_dir / "chart_scores.csv", index=False)
    output = evaluate_report(read_records(SPLIT), table)
    output["max_abs_score_difference"] = differences
    (args.out_dir / "metrics.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
