#!/usr/bin/env python
"""make_h4c_splits -- build the H4c (mapset-clean) split used by the E1/E3 plan.

Protocol (docs/plans/2026-11-26_d2v_e1_e3_implementation.md §3):

  * chart side: map the *full* D2V holdout list to beatmapset_id; remove every
    chart of those sets from the D pretraining pool; mark the behaviour
    train/val rows of those sets as dropped (test rows are untouched).
  * player side: after the chart filter, drop val rows whose base player has no
    remaining train row (they would otherwise be val-only players).
  * QA: test rows must be identical to the H4 mother table; train/val/test
    charts, base players and mapsets must be pairwise disjoint; the filtered
    pretraining pool must not share a mapset with the holdout.

Inputs are produced by scripts/step1_holdout_split.py:
  python scripts/step1_holdout_split.py \
    --in data/processed/step1_full_pairbest.parquet \
    --holdout-ids data2vec_main/splits/holdout/eval_ids.txt \
    --out-prefix data/processed/step1_h4c_base --seeds 1,2,3,4,5 \
    --player-frac 0.6 --bins 5 --val-chart-frac 0.1

Outputs:
  data2vec_main/splits/h4c/pretrain_ids.txt
  data2vec_main/splits/h4c/summary.json
  data/processed/step1_h4c_s<seed>.parquet
  data/processed/step1_h4c_s<seed>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_ids(path: str | Path) -> set[int]:
    return {int(x) for x in Path(path).read_text().split() if x.strip()}


def load_meta(path: str | Path) -> dict[int, int]:
    df = pd.read_csv(path, usecols=["beatmap_id", "beatmapset_id"])
    return {int(b): int(s) for b, s in zip(df.beatmap_id, df.beatmapset_id)}


def set_col(df: pd.DataFrame, set_of: dict[int, int]) -> np.ndarray:
    missing = ~df["beatmap_id"].isin(set_of.keys())
    if missing.any():
        raise SystemExit("%d charts missing beatmapset metadata (e.g. %s)"
                         % (int(missing.sum()),
                            df.loc[missing, "beatmap_id"].head(5).tolist()))
    return df["beatmap_id"].map(set_of).to_numpy()


def qa_split(out: pd.DataFrame, base: pd.DataFrame, holdout: set[int],
             holdout_sets: set[int], set_of: dict[int, int], seed: int,
             n_val_only_rows: int, n_val_only_players: int,
             n_train_dropped: int, n_val_dropped: int) -> dict:
    test = out[out.split == "test"]
    base_test = base[base.split == "test"]
    cols = [c for c in ("player_id", "beatmap_id", "loss") if c in base.columns]
    same_rows = (len(test) == len(base_test)
                 and test[cols].sort_values(cols).reset_index(drop=True).equals(
                     base_test[cols].sort_values(cols).reset_index(drop=True)))
    if not same_rows:
        raise SystemExit(f"seed {seed}: filtered test rows differ from the base table")

    tr = out[out.split == "train"]
    va = out[out.split == "val"]
    charts = {name: set(part.beatmap_id.astype(int)) for name, part in
              (("train", tr), ("val", va), ("test", test))}
    players = {name: set(part.player_id_base.astype(int)) for name, part in
               (("train", tr), ("val", va), ("test", test))}
    sets = {name: {set_of[c] for c in ids} for name, ids in charts.items()}
    checks = {
        "test_rows_match_base": bool(same_rows),
        "train_test_charts_disjoint": not (charts["train"] & charts["test"]),
        "val_test_charts_disjoint": not (charts["val"] & charts["test"]),
        "train_val_charts_disjoint": not (charts["train"] & charts["val"]),
        "train_test_players_disjoint": not (players["train"] & players["test"]),
        "val_test_players_disjoint": not (players["val"] & players["test"]),
        "train_test_mapsets_disjoint": not (sets["train"] & sets["test"]),
        "val_test_mapsets_disjoint": not (sets["val"] & sets["test"]),
        "val_players_subset_train_players": players["val"] <= players["train"],
        "test_charts_subset_holdout": charts["test"] <= holdout,
        "no_train_val_mapset_in_holdout": not ((sets["train"] | sets["val"])
                                               & holdout_sets),
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise SystemExit(f"seed {seed}: H4c QA failed: {bad}")
    return {
        "seed": int(seed),
        "rows": {k: int(v) for k, v in out.split.value_counts().items()},
        "charts": {k: int(len(v)) for k, v in charts.items()},
        "players": {k: int(len(v)) for k, v in players.items()},
        "mapsets": {k: int(len(v)) for k, v in sets.items()},
        "n_val_only_rows_dropped": int(n_val_only_rows),
        "n_val_only_players_dropped": int(n_val_only_players),
        "n_train_rows_dropped_by_mapset": int(n_train_dropped),
        "n_val_rows_dropped_by_mapset": int(n_val_dropped),
        "checks": checks,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-prefix", type=Path,
                    default=ROOT / "data/processed/step1_h4c_base")
    ap.add_argument("--meta", type=Path,
                    default=ROOT / "data/processed/beatmap_meta_full.csv")
    ap.add_argument("--holdout-ids", type=Path,
                    default=ROOT / "data2vec_main/splits/holdout/eval_ids.txt")
    ap.add_argument("--pretrain-ids", type=Path,
                    default=ROOT / "data2vec_main/splits/mapset_holdout/pretrain_ids.txt")
    ap.add_argument("--out-prefix", type=Path,
                    default=ROOT / "data/processed/step1_h4c")
    ap.add_argument("--pretrain-out", type=Path,
                    default=ROOT / "data2vec_main/splits/h4c/pretrain_ids.txt")
    ap.add_argument("--summary", type=Path,
                    default=ROOT / "data2vec_main/splits/h4c/summary.json")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    set_of = load_meta(args.meta)
    holdout = read_ids(args.holdout_ids)
    missing = [c for c in holdout if c not in set_of]
    if missing:
        raise SystemExit(f"{len(missing)} holdout ids missing beatmapset metadata")
    holdout_sets = {set_of[c] for c in holdout}

    # ---- mapset-clean D pretraining pool
    pre = read_ids(args.pretrain_ids)
    pre_kept = sorted(c for c in pre if set_of.get(c) not in holdout_sets)
    removed = sorted(set(pre) - set(pre_kept))
    pre_sets = {set_of[c] for c in pre_kept}
    if pre_sets & holdout_sets:
        raise SystemExit("filtered pretraining pool still shares a holdout mapset")
    if holdout & set(pre_kept):
        raise SystemExit("filtered pretraining pool still contains holdout charts")
    args.pretrain_out.parent.mkdir(parents=True, exist_ok=True)
    args.pretrain_out.write_text("\n".join(str(c) for c in pre_kept) + "\n")
    print(f"[h4c] pretrain pool {len(pre)} -> {len(pre_kept)} "
          f"(removed {len(removed)} charts in {len(holdout_sets)} holdout sets)")

    results = {"pretrain": {
        "input": str(args.pretrain_ids), "output": str(args.pretrain_out),
        "n_before": len(pre), "n_after": len(pre_kept),
        "n_removed": len(removed),
        "n_holdout_charts": len(holdout),
        "n_holdout_mapsets": len(holdout_sets),
        "removed_mapsets_sample": [set_of[c] for c in removed[:20]],
    }, "splits": []}

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        base_path = Path(f"{args.base_prefix}_s{seed}.parquet")
        out_path = Path(f"{args.out_prefix}_s{seed}.parquet")
        if not base_path.exists():
            raise SystemExit(f"missing base split: {base_path}")
        if out_path.exists() and not args.force:
            print(f"[h4c] {out_path} exists; skip (use --force)")
            continue
        base = pd.read_parquet(base_path)
        for col in ("split", "beatmap_id", "player_id", "player_id_base"):
            if col not in base.columns:
                raise SystemExit(f"{base_path}: missing column {col}")
        df = base.copy()
        gset = set_col(df, set_of)
        is_train_val = df.split.isin(["train", "val"]).to_numpy()
        sibling = is_train_val & np.isin(gset, list(holdout_sets))
        n_train_dropped = int((sibling & (df.split == "train").to_numpy()).sum())
        n_val_dropped = int((sibling & (df.split == "val").to_numpy()).sum())
        df.loc[sibling, "split"] = "dropped"

        train_players = set(df.loc[df.split == "train", "player_id_base"].astype(int))
        val_only = (df.split == "val").to_numpy() & ~df.player_id_base.isin(train_players).to_numpy()
        n_val_only_rows = int(val_only.sum())
        n_val_only_players = int(df.loc[val_only, "player_id_base"].nunique())
        df.loc[val_only, "split"] = "dropped"

        info = qa_split(df, base, holdout, holdout_sets, set_of, seed,
                        n_val_only_rows, n_val_only_players,
                        n_train_dropped, n_val_dropped)
        info["source_table"] = str(base_path)
        info["out_table"] = str(out_path)
        df.to_parquet(out_path, index=False)
        Path(f"{args.out_prefix}_s{seed}.json").write_text(
            json.dumps(info, indent=1, ensure_ascii=False) + "\n")
        results["splits"].append(info)
        print(f"[h4c] s{seed}: rows={info['rows']} charts={info['charts']} "
              f"val-only rows dropped={n_val_only_rows}")

    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print(f"[h4c] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
