#!/usr/bin/env python3
"""Compare fixed chart scores under record-weighted Bradley–Terry NLL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_scores(path: Path) -> pd.Series:
    scores = pd.read_parquet(path, columns=["beatmap_id", "d"]).set_index(
        "beatmap_id", verify_integrity=True,
    )["d"]
    if not np.isfinite(scores).all():
        raise ValueError(f"{path}: non-finite difficulty scores")
    return scores


def compare(rows: pd.DataFrame, baseline: pd.Series, candidate: pd.Series,
            bootstrap: int, seed: int) -> dict:
    if not baseline.index.sort_values().equals(candidate.index.sort_values()):
        raise ValueError("baseline and candidate must score the same charts")
    rows = rows.loc[rows["beatmap_id"].isin(baseline.index)].copy()
    if rows.duplicated(["player_id", "beatmap_id"]).any():
        raise ValueError("expected unique (player_id, beatmap_id) records")
    segments = []
    for _, group in rows.groupby("player_id", sort=False):
        n = len(group)
        if n < 2:
            continue
        if group["player_id_base"].nunique(dropna=False) != 1:
            raise ValueError("a player segment must belong to a single account")
        left, right = np.triu_indices(n, 1)
        loss = group["loss"].to_numpy()
        target = np.where(loss[left] == loss[right], 0.5, loss[left] < loss[right])
        ids = group["beatmap_id"]
        scores = np.column_stack((baseline.loc[ids], candidate.loc[ids])).astype(
            np.float64, copy=False,
        )
        logits = scores[right] - scores[left]
        sums = (np.logaddexp(0, logits) - target[:, None] * logits).sum(axis=0)
        segments.append((group["player_id_base"].iloc[0], n, len(left), *sums,
                         *(2.0 / (n - 1) * sums)))
    if not segments:
        raise ValueError("no eligible comparisons")
    names = ["account", "records", "pairs", "pair_baseline", "pair_candidate",
             "record_baseline", "record_candidate"]
    accounts = pd.DataFrame(segments, columns=names).groupby("account").sum()
    total = accounts.sum()
    delta = (accounts["record_candidate"] - accounts["record_baseline"]).to_numpy()
    mass = accounts["records"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(accounts), size=(bootstrap, len(accounts)), dtype=np.int32)
    replicates = delta[draws].sum(axis=1) / mass[draws].sum(axis=1)
    return {
        "accounts": len(accounts),
        "records": int(total["records"]),
        "pairs": int(total["pairs"]),
        "pair_nll": {m: float(total[f"pair_{m}"] / total["pairs"])
                     for m in ("baseline", "candidate")},
        "record_nll": {m: float(total[f"record_{m}"] / total["records"])
                       for m in ("baseline", "candidate")},
        "record_delta_candidate_minus_baseline": float(delta.sum() / mass.sum()),
        "record_delta_account_bootstrap_ci95": np.quantile(
            replicates, [0.025, 0.975],
        ).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-table", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    rows = pd.read_parquet(args.split_table, filters=[("split", "==", args.split)])
    if "label_ok" in rows:
        rows = rows[rows["label_ok"]]
    report = compare(rows, load_scores(args.baseline), load_scores(args.candidate),
                     args.bootstrap, args.seed)
    report.update({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
