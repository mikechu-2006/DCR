#!/usr/bin/env python3
"""Recompute the course report main table from per-chart predictions and fixed-180 records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from master_table_fixed180 import bt_stack, metrics_for, pairs, weights

ROOT = Path(__file__).resolve().parents[1]
FULL_SPLIT = ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet"
SPLIT = ROOT / "results/report/evaluation_records.csv.gz"
SCORES = ROOT / "results/report/chart_scores.csv"
FIXED180 = ROOT / "results/unified/fixed180_a995_s1"
LONG = ROOT / "results/fixed180_60s"
PARTS = ("val", "test")
METADATA = ["log_n", "od", "log_duration"]
RATINGS = ["msd", "sunny"]
BASELINE_COLUMNS = ["beatmap_id", "split", *RATINGS, "star", "cm3p", *METADATA]
MAIN_PREDICTIONS = ["dcr_16", "dcr_60_selected"]
ABLATION_PREDICTIONS = ["dcr_60_endpoint", "frozen_16", "frozen_60"]


def read_ensemble(directory, pattern, suffix, part):
    files = sorted(directory.glob(f"{pattern}/d_{part}_{suffix}.parquet"))
    if len(files) != 5:
        raise ValueError(f"Expected five {part} readouts in {directory}, found {len(files)}")
    scores = pd.concat([pd.read_parquet(p).set_index("beatmap_id").d for p in files], axis=1)
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError(f"{part} readouts in {directory} must cover the same charts")
    return scores.mean(axis=1)


def export_scores(records, destination, readout_dir, signal_path, meta_path, cm3p_path):
    signals = pd.read_parquet(signal_path)
    signals = signals.drop_duplicates("beatmap_id").set_index("beatmap_id")
    meta = pd.read_csv(meta_path, usecols=["beatmap_id", "hit_length", "star"])
    meta = meta.drop_duplicates("beatmap_id").set_index("beatmap_id")
    cm3p = pd.read_parquet(cm3p_path)
    cm3p = cm3p.set_index("beatmap_id").d_mlp_ens
    sources = {
        "dcr_16": (FIXED180 / "d300k_lp/seed_sweep", "random_s*", "uncapped"),
        "dcr_60_selected": (LONG / "runs250k", "head_s*", "p2"),
        "dcr_60_endpoint": (LONG / "runs", "head_s[0-4]", "p2"),
        "frozen_16": (LONG / "runs_ssl16", "head_s*", "p2"),
        "frozen_60": (LONG / "runs_ssl60", "head_s*", "p2"),
    }
    if readout_dir:
        branches = {
            "dcr_16": "ft16", "dcr_60_selected": "ft60-selected", "dcr_60_endpoint": "ft60",
            "frozen_16": "ssl16", "frozen_60": "ssl60",
        }
        sources = {name: (readout_dir / branch, "head_s[0-4]", "p2") for name, branch in branches.items()}
    tables = []
    for part in PARTS:
        ids = sorted(records.loc[records.split == part, "beatmap_id"].unique())
        table = pd.DataFrame(index=pd.Index(ids, name="beatmap_id"))
        table["split"] = part
        table["sunny"] = signals.sunny_star
        table["msd"] = signals.msd_overall
        table["star"] = meta.star
        table["od"] = signals.od
        table["log_duration"] = np.log(meta.hit_length)
        table["log_n"] = np.log1p(signals.n_notes)
        table["cm3p"] = cm3p
        for name, source in sources.items():
            table[name] = read_ensemble(*source, part)
        covered = np.isfinite(table.drop(columns="split")).all(axis=1)
        expected = {"val": 1450, "test": 1357}
        if covered.sum() != expected[part]:
            raise ValueError(f"Unexpected {part} score coverage: {covered.sum()} charts")
        tables.append(table.loc[covered])
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables).to_csv(destination)


def ordinal_records(records):
    """Keep only opaque groups and the ordinal labels used by report metrics."""
    tables = []
    for part in PARTS:
        rows = records.loc[records.split == part].copy()
        rows["loss"] = rows.groupby("player_id", sort=False).loss.rank(method="dense").astype(int)
        rows["player_id"] = pd.factorize(rows.player_id, sort=False)[0]
        rows["player_id_base"] = pd.factorize(rows.player_id_base, sort=True)[0]
        tables.append(rows)
    return pd.concat(tables, ignore_index=True)


def export_records(records, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    ordinal_records(records).to_csv(
        destination, index=False, compression={"method": "gzip", "mtime": 0},
    )


def comparison_inputs(records, chart_scores):
    scores = {}
    comparisons = {}
    positions = {}
    for part in PARTS:
        rows = records[records.split == part]
        part_scores = chart_scores[chart_scores.split == part].set_index("beatmap_id")
        ids = sorted(part_scores.index)
        if not part_scores.index.is_unique or not set(ids).issubset(rows.beatmap_id):
            raise ValueError(f"Chart coverage differs from the fixed-180 {part} records")
        rows = rows[rows.beatmap_id.isin(ids)]
        scores[part] = part_scores.reindex(ids).drop(columns="split")
        positions[part] = {beatmap_id: i for i, beatmap_id in enumerate(ids)}
        comparisons[part] = {**pairs(rows, positions[part]), "rows": rows}

    coverage = {
        part: {
            "charts": len(positions[part]),
            "records": len(comparisons[part]["rows"]),
            "segments": comparisons[part]["n_players"],
            "pairs": len(comparisons[part]["y"]),
        }
        for part in PARTS
    }
    expected = {
        "val": {"charts": 1450, "records": 39351, "pairs": 96098},
        "test": {"charts": 1357, "records": 102782, "pairs": 838959, "segments": 16080},
    }
    for part in PARTS:
        if any(coverage[part][key] != value for key, value in expected[part].items()):
            raise ValueError(f"Unexpected fixed-180 {part} coverage: {coverage[part]}")
    return scores, comparisons, positions, coverage


def fit_report_scores(scores, val, include_ablations=False):
    pair_weights = weights("record", val["pn"], val["n_players"])

    def stack(base, features):
        return bt_stack(
            *[scores[part][[base, *features]].to_numpy() for part in PARTS],
            val["y"], val["ia"], val["ib"], pair_weights,
        )[:2]

    def pool(name, first, second):
        columns = [first, second]
        means = scores["val"][columns].mean()
        for frame in scores.values():
            normalised = frame[columns] / means
            frame[name] = np.sqrt(normalised.pow(2).mean(axis=1))

    pool("dcr", "dcr_16", "dcr_60_selected")
    main = {name: tuple(scores[part][col].to_numpy() for part in PARTS)
            for name, col in [("Sunny", "sunny"), ("MinaCalc (MSD)", "msd"), ("osu! star rating", "star")]}
    for name, base in [("CM3P", "cm3p"), ("DCR", "dcr")]:
        main[f"{name}+metadata"] = stack(base, METADATA)
        main[f"{name}+metadata+ratings"] = stack(base, [*RATINGS, *METADATA])
    ablations = {}
    if include_ablations:
        pool("frozen_pooled", "frozen_16", "frozen_60")
        pool("dcr_pooled_endpoint", "dcr_16", "dcr_60_endpoint")
        for base in ("frozen_16", "frozen_60", "frozen_pooled", "dcr_16", "dcr_60_endpoint", "dcr_pooled_endpoint"):
            ablations[base] = tuple(scores[part][base].to_numpy() for part in PARTS)
            ablations[f"{base}+metadata+ratings"] = stack(base, [*RATINGS, *METADATA])
            if base.startswith("dcr_"):
                ablations[f"{base}+metadata"] = stack(base, METADATA)
    return main, ablations


def ablation_intervals(ablations, results, test):
    rows = test["rows"]
    segment_accounts = rows.groupby("player_id", sort=False).player_id_base.first().to_numpy()
    _, accounts = np.unique(segment_accounts[test["player"]], return_inverse=True)
    record_weights = weights("record", test["pn"], test["n_players"])
    sizes = np.bincount(accounts, weights=record_weights)
    n = len(sizes)

    def loss(name):
        key = f"{name}+metadata+ratings"
        score = ablations[key][1]
        z = results[key]["beta_record"] * (score[test["ib"]] - score[test["ia"]])
        return np.logaddexp(0, z) - test["y"] * z

    contrasts = [
        ("dcr_60_endpoint", "dcr_16"),
        ("frozen_pooled", "frozen_16"),
        ("frozen_pooled", "frozen_60"),
        ("dcr_pooled_endpoint", "dcr_16"),
        ("dcr_pooled_endpoint", "dcr_60_endpoint"),
        ("dcr_pooled_endpoint", "frozen_pooled"),
    ]
    intervals = {}
    for first, second in contrasts:
        totals = np.bincount(accounts, weights=record_weights * (loss(first) - loss(second)))
        rng = np.random.default_rng(20261201)
        samples = np.empty(2000)
        for i in range(len(samples)):
            pick = rng.integers(0, n, size=n)
            samples[i] = totals[pick].sum() / sizes[pick].sum()
        intervals[f"{first} minus {second}"] = {
            "difference": totals.sum() / sizes.sum(),
            "ci_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return intervals


def read_records(split):
    columns = ["beatmap_id", "player_id", "player_id_base", "loss", "split"]
    if split.suffix == ".parquet":
        records = pd.read_parquet(split, columns=columns)
    else:
        records = pd.read_csv(split, usecols=columns)
    records["loss"] = records.loss.astype(np.float64)
    return records


def evaluate_report(records, chart_scores, include_ablations=False):
    needed = BASELINE_COLUMNS + MAIN_PREDICTIONS
    if include_ablations:
        needed += ABLATION_PREDICTIONS
    missing = [column for column in needed if column not in chart_scores]
    if missing:
        raise ValueError(f"Score table is missing columns: {', '.join(missing)}")
    if not np.isfinite(chart_scores[needed[2:]].to_numpy()).all():
        raise ValueError("Score table contains non-finite predictions or metadata")
    scores, comparisons, positions, coverage = comparison_inputs(records, chart_scores)
    val, test = (comparisons[part] for part in PARTS)
    pos = positions["test"]
    main_scores, ablations = fit_report_scores(scores, val, include_ablations)
    results = {name: metrics_for(dv, dt, val, test, len(pos), pos)
               for name, (dv, dt) in {**main_scores, **ablations}.items()}
    for metrics in results.values():
        metrics.pop("spearman_chart")
    print("| Method | Record NLL ↓ | ρ_lw ↑ | Direction accuracy ↑ |")
    print("|---|---:|---:|---:|")
    for name in main_scores:
        row = results[name]
        print(f"| {name} | {row['record']:.4f} | {row['spearman_lw']:.4f} | {row['acc_record']:.2%} |")
    output = {"coverage": coverage, "metrics": results}
    if ablations:
        output["intervals"] = ablation_intervals(ablations, results, test)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, help="Ordinal CSV bundle or original fixed-180 parquet")
    parser.add_argument("--scores", type=Path, default=SCORES,
                        help="Per-chart score CSV. Defaults to the report's bundled predictions.")
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--export-scores", type=Path, help="Export chart scores from the original run artifacts and exit")
    export.add_argument("--export-records", type=Path, help="Export ordinal evaluation records from the original split and exit")
    parser.add_argument("--readout-dir", type=Path, help="Use newly fitted readouts under this directory when exporting chart scores")
    parser.add_argument("--signals", type=Path, default=ROOT / "data/processed/rank_signals_1k.parquet")
    parser.add_argument("--meta", type=Path, default=ROOT / "data/processed/beatmap_meta_full.csv")
    parser.add_argument("--cm3p-scores", type=Path, default=FIXED180 / "master_table/cm3p_scores_sweep.parquet")
    parser.add_argument("--ablations", action="store_true", help="Include the matched fine-tuning and window-scale runs in the JSON output")
    parser.add_argument("--output", type=Path, help="Write unrounded results and cohort counts as JSON")
    args = parser.parse_args()
    split = args.split or (FULL_SPLIT if args.export_scores or args.export_records else SPLIT)
    if not split.is_file():
        parser.error(f"missing {split}; see docs/reproduction.md for the matching data split")
    records = read_records(split)
    if args.export_scores:
        export_scores(records, args.export_scores, args.readout_dir, args.signals, args.meta, args.cm3p_scores)
        return
    if args.export_records:
        export_records(records, args.export_records)
        return

    output = evaluate_report(records, pd.read_csv(args.scores, float_precision="round_trip"), args.ablations)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
