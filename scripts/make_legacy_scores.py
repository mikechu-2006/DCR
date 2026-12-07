#!/usr/bin/env python
"""make_legacy_scores -- assemble a per-chart score table for rank_metric_suite.

The legacy multiseed experiments stored their per-chart scores in
`signals.parquet` files whose column set differs between families
(1k uses the full 7-signal table, the randommerge HPC arms use
`signals_all.parquet`).  This helper produces the one file the unified
engine wants: a parquet with a unique `beatmap_id` column plus one numeric
column per proposed difficulty, optionally enriched with `msd_overall`
joined from a wider signal table.

Examples
--------
python scripts/make_legacy_scores.py \
  --signals results/p4_multiseed/p2/s1/signals.parquet \
  --msd-source data/processed/rank_signals_1k.parquet \
  --out results/unified/legacy/scores/1k-p2-s1.parquet

python scripts/make_legacy_scores.py \
  --signals results/randommerge_p2p4_hpc/p2/s1/signals_all.parquet \
  --msd-source data/processed/rank_signals_randommerge_od.parquet \
  --out results/unified/legacy/scores/randommerge-p2-s1.parquet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signals", type=Path, required=True,
                    help="source parquet with beatmap_id + one column per score")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--msd-source", type=Path, default=None,
                    help="optional parquet with beatmap_id + msd column to merge")
    ap.add_argument("--msd-column", default="msd_overall")
    ap.add_argument("--drop-columns", default="chart_fold,split,fold",
                    help="comma-separated non-score columns to drop before writing")
    ap.add_argument("--require-msd", action="store_true",
                    help="fail if the msd source does not cover every chart")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sig = pd.read_parquet(args.signals)
    if "beatmap_id" not in sig.columns:
        raise SystemExit(f"{args.signals}: missing beatmap_id column")
    if sig["beatmap_id"].duplicated().any():
        raise SystemExit(f"{args.signals}: duplicated beatmap_id")

    drop = {c.strip() for c in args.drop_columns.split(",") if c.strip()}
    score_cols = [c for c in sig.columns if c != "beatmap_id" and c not in drop]
    if not score_cols:
        raise SystemExit(f"{args.signals}: no score columns left")

    out = sig[["beatmap_id", *score_cols]].copy()
    out["beatmap_id"] = out["beatmap_id"].astype("int64")
    out = out.sort_values("beatmap_id").reset_index(drop=True)

    if args.msd_source is not None:
        msd = pd.read_parquet(args.msd_source, columns=["beatmap_id", args.msd_column])
        if msd["beatmap_id"].duplicated().any():
            raise SystemExit(f"{args.msd_source}: duplicated beatmap_id")
        out = out.merge(msd.rename(columns={args.msd_column: "msd_overall"}),
                        on="beatmap_id", how="left", validate="one_to_one")
        miss = int(out["msd_overall"].isna().sum())
        print(f"[scores] {args.signals} -> {args.out}: {len(out):,} charts, "
              f"{len(score_cols) + (1 if args.msd_source else 0)} score columns, "
              f"msd missing on {miss:,} charts", flush=True)
        if args.require_msd and miss:
            raise SystemExit("missing msd_overall for some charts")
    else:
        print(f"[scores] {args.signals} -> {args.out}: {len(out):,} charts, "
              f"{len(score_cols)} score columns", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
