#!/usr/bin/env python3
"""Re-split fixed180 train+val into a P4 train/val, keeping test unchanged.

Current fixed180 H4 split:
  test  = held-out players x held-out charts (fixed, unchanged here)
  train = train players x non-holdout charts
  val   = train players x 10% chart-disjoint subset (players seen in train)

This script keeps the test rows exactly as they are and re-splits the old
train+val pool with the P4 double-cold-start rule:
  players: 60/40 stratified by pool activity
  charts : 60/40 stratified by pool popularity
  new train = train players x train charts (6x6)
  new val   = val players   x val charts   (4x4)
  dropped   = off-diagonal blocks (kept for BT ceiling)

Output keeps the step1 schema and adds split_orig / p4_block / p4_pool.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from step1_p4_split import _stratified  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_p4split_s1.parquet")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--player-frac", type=float, default=0.6)
    ap.add_argument("--chart-frac", type=float, default=0.6)
    ap.add_argument("--bins", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_parquet(args.inp)
    if "split" not in df.columns:
        raise SystemExit(f"{args.inp}: no split column")
    if "player_id_base" not in df.columns:
        df = df.copy()
        df["player_id_base"] = df["player_id"]

    is_test = df["split"].to_numpy() == "test"
    pool = df.loc[~is_test].copy()
    base = pool["player_id_base"].to_numpy()
    bid = pool["beatmap_id"].to_numpy()
    players = np.sort(pd.unique(base))
    charts = np.sort(pd.unique(bid))

    player_weight = pd.Series(base).value_counts().reindex(players).to_numpy(np.float64)
    chart_weight = (pool.groupby("beatmap_id")["player_id_base"].nunique()
                    .reindex(charts).to_numpy(np.float64))

    p_train_mask = _stratified(players, player_weight, args.player_frac,
                               args.seed * 2 + 1, args.bins)
    c_train_mask = _stratified(charts, chart_weight, args.chart_frac,
                               args.seed * 2 + 2, args.bins)
    train_players = players[p_train_mask]
    val_players = players[~p_train_mask]
    train_charts = charts[c_train_mask]
    val_charts = charts[~c_train_mask]

    p_train = np.isin(base, train_players)
    p_val = np.isin(base, val_players)
    c_train = np.isin(bid, train_charts)
    c_val = np.isin(bid, val_charts)

    new_split = np.full(len(df), "test", dtype=object)
    p4_block = np.full(len(df), "test_external_4x4", dtype=object)
    p4_pool = np.full(len(df), "test", dtype=object)
    pool_idx = np.flatnonzero(~is_test)
    p4_pool[pool_idx] = "pool"

    def put(mask, name, block):
        idx = pool_idx[mask]
        new_split[idx] = name
        p4_block[idx] = block

    put(p_train & c_train, "train", "train_6x6")
    put(p_val & c_val, "val", "val_4x4")
    put(p_train & c_val, "dropped", "train_player_val_chart")
    put(p_val & c_train, "dropped", "val_player_train_chart")

    out = df.copy()
    out["split_orig"] = df["split"]
    out["split"] = new_split
    out["p4_block"] = p4_block
    out["p4_pool"] = p4_pool

    # Checks: test rows are unchanged; the three eval sets are player/chart disjoint.
    test_old = df.loc[df["split"] == "test"]
    test_new = out.loc[out["split"] == "test"]
    same_test = (len(test_old) == len(test_new) and
                 test_old["beatmap_id"].tolist() == test_new["beatmap_id"].tolist() and
                 test_old["player_id_base"].tolist() == test_new["player_id_base"].tolist() and
                 np.array_equal(test_old["loss"].to_numpy(), test_new["loss"].to_numpy()))
    sets = {s: out[out["split"] == s] for s in ("train", "val", "test")}
    base_sets = {s: set(v["player_id_base"].tolist()) for s, v in sets.items()}
    chart_sets = {s: set(v["beatmap_id"].tolist()) for s, v in sets.items()}
    checks = {
        "test_rows_unchanged": bool(same_test),
        "train_val_players_disjoint": not bool(base_sets["train"] & base_sets["val"]),
        "train_test_players_disjoint": not bool(base_sets["train"] & base_sets["test"]),
        "val_test_players_disjoint": not bool(base_sets["val"] & base_sets["test"]),
        "train_val_charts_disjoint": not bool(chart_sets["train"] & chart_sets["val"]),
        "train_test_charts_disjoint": not bool(chart_sets["train"] & chart_sets["test"]),
        "val_test_charts_disjoint": not bool(chart_sets["val"] & chart_sets["test"]),
    }
    if not all(checks.values()):
        raise SystemExit(f"split checks failed: {checks}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    info = {
        "in": str(args.inp), "out": str(args.out), "seed": int(args.seed),
        "player_frac": float(args.player_frac), "chart_frac": float(args.chart_frac),
        "bins": int(args.bins), "checks": checks,
        "n_players_pool": int(players.size),
        "n_train_players": int(train_players.size),
        "n_val_players": int(val_players.size),
        "n_charts_pool": int(charts.size),
        "n_train_charts": int(train_charts.size),
        "n_val_charts": int(val_charts.size),
        "rows": {k: int(v) for k, v in out["split"].value_counts().items()},
        "blocks": {k: int(v) for k, v in out["p4_block"].value_counts().items()},
        "players": {s: int(v["player_id_base"].nunique()) for s, v in sets.items()},
        "charts": {s: int(v["beatmap_id"].nunique()) for s, v in sets.items()},
        "test_orig_rows": int(len(test_old)),
    }
    (args.out.with_suffix(".json")).write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()