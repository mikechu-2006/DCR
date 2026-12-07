"""Reproduce the account-held-out Full comparison shown on the DCR poster."""
import hashlib
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dcr import rank_metrics
from scripts.step2_cm3p_rank import fit_linear

SEED = 3111
L2 = 0.001
INPUTS = {
    "plays": "step1_full_pairbest.parquet",
    "rules": "rank_signals_1k.parquet",
    "metadata": "beatmap_meta_full.csv",
    "data2vec": "chart_content_d2v_a20d_prod.parquet",
    "cm3p": "chart_content_cm3p_local.parquet",
}


def sample_comparisons(rows, limit, rng):
    # Each index addresses one pair in the row-major upper triangle of a segment.
    sizes = rows.groupby("player_id", sort=False).size().to_numpy()
    start = np.r_[0, np.cumsum(sizes)]
    cumulative = np.r_[0, np.cumsum(sizes * (sizes - 1) // 2)]
    total = int(cumulative[-1])
    sampled = np.sort(rng.choice(total, min(total, limit), replace=False))
    group = np.searchsorted(cumulative, sampled, side="right") - 1
    n = sizes[group]
    offset = sampled - cumulative[group]
    edge = 2 * n - 1
    i = ((edge - np.sqrt(edge * edge - 8 * offset)) / 2).astype(np.int64)
    j = i + 1 + offset - i * (2 * n - i - 1) // 2
    assert np.all((0 <= i) & (i < j) & (j < n))
    left, right = start[group] + i, start[group] + j
    item, loss = rows["item"].to_numpy(), rows["loss"].to_numpy()
    outcome = np.where(loss[left] == loss[right], 0.5, loss[left] < loss[right])
    return item[left], item[right], outcome, rows["player_id_base"].to_numpy()[left], total


def make_pair_table(a, b, y, n_items):
    swap = a > b
    key = np.minimum(a, b).astype(np.int64) * n_items + np.maximum(a, b)
    pairs, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    wins = np.bincount(inverse, weights=np.where(swap, 1 - y, y))
    return rank_metrics.PairTable(
        pairs // n_items, pairs % n_items, wins, counts - wins, n_items, len(a),
        int(np.count_nonzero(y == 0.5)),
    )


def all_test_nll(groups, item, loss, scores):
    segment_losses = []
    for group in groups:
        if len(group) < 2:
            continue
        left, right = np.triu_indices(len(group), k=1)
        observed = loss[group]
        outcome = np.where(observed[left] == observed[right], 0.5, observed[left] < observed[right])
        difficulty = scores[item[group]]
        logits = difficulty[right] - difficulty[left]
        segment_losses.append(float(np.sum(np.logaddexp(0, logits) - outcome * logits)))
    return fsum(segment_losses)


def main():
    rng = np.random.default_rng(SEED)
    paths = {key: ROOT / "data/processed" / name for key, name in INPUTS.items()}
    rows = pd.read_parquet(paths["plays"], columns=["beatmap_id", "player_id", "player_id_base", "loss"])
    rules = pd.read_parquet(paths["rules"], columns=["beatmap_id", "sunny_star", "msd_overall"])
    meta = pd.read_csv(paths["metadata"], usecols=["beatmap_id", "star"])
    features = rules.merge(meta, on="beatmap_id", validate="one_to_one")
    for method in ("data2vec", "cm3p"):
        vectors = pd.read_parquet(paths[method], columns=["beatmap_id", "embedding", "checksum_ok"])
        vectors = vectors.loc[vectors["checksum_ok"], ["beatmap_id", "embedding"]]
        features = features.merge(vectors.rename(columns={"embedding": method}),
                                  on="beatmap_id", validate="one_to_one")
    features = features[np.isfinite(features[["sunny_star", "msd_overall", "star"]]).all(axis=1)]
    features = features[features["beatmap_id"].isin(rows["beatmap_id"])].sort_values("beatmap_id")
    chart_index = pd.Series(np.arange(len(features)), index=features["beatmap_id"])
    rows = rows[rows["beatmap_id"].isin(chart_index.index)].copy()
    assert not rows.duplicated(["player_id", "beatmap_id"]).any()
    assert rows.groupby("player_id")["player_id_base"].nunique().max() == 1
    rows["item"] = rows["beatmap_id"].map(chart_index).astype(np.int32)
    rows = rows.sort_values(["player_id", "item"])
    accounts = rng.permutation(np.sort(rows["player_id_base"].unique()))
    held_out = rows["player_id_base"].isin(accounts[:len(accounts) // 5])
    train, test = rows[~held_out], rows[held_out]
    assert not set(train["player_id_base"]) & set(test["player_id_base"])
    train_a, train_b, train_y, _, full_train = sample_comparisons(train, 2_000_000, rng)
    test_a, test_b, test_y, test_account, full_test = sample_comparisons(test, 1_000_000, rng)
    train_table = make_pair_table(train_a, train_b, train_y, len(features))
    active_train_features = np.unique(np.r_[train_a, train_b])
    cluster_ids, cluster = np.unique(test_account, return_inverse=True)
    cluster_size = np.bincount(cluster)
    boot_indices = rng.integers(0, len(cluster_ids), size=(2000, len(cluster_ids)), dtype=np.int32)
    boot_size = cluster_size[boot_indices].sum(axis=1)
    test_groups = list(test.groupby("player_id", sort=False).indices.values())
    test_item, test_loss = test["item"].to_numpy(), test["loss"].to_numpy()

    ext = features[["sunny_star", "msd_overall"]].to_numpy()
    matrices = {
        "sunny": ext[:, :1],
        "rules": ext,
        "data2vec": np.column_stack([np.stack(features["data2vec"]), ext]),
        "cm3p": np.column_stack([np.stack(features["cm3p"]), ext]),
        "official": features[["star"]].to_numpy(),
    }
    metrics = {}
    baseline = None
    for name, raw in matrices.items():
        assert np.isfinite(raw).all()
        train_features = raw[active_train_features]
        standard_deviation = train_features.std(axis=0)
        x = (raw - train_features.mean(axis=0)) / np.where(standard_deviation > 0, standard_deviation, 1)
        weights, train_nll = fit_linear(x, train_table, L2)
        if raw.shape[1] == 1:
            assert weights[0] >= 0
        scores = x @ weights
        logits = scores[test_b] - scores[test_a]
        losses = np.logaddexp(0, logits) - test_y * logits
        spearman = rank_metrics.per_player_spearman(
            test_groups, test_item, -test_loss, scores, min_l=10,
        )
        row = {
            "nll": float(losses.mean()),
            "nll_all_test": all_test_nll(test_groups, test_item, test_loss, scores) / full_test,
            "train_nll": train_nll,
            "spearman_macro": spearman["macro"],
            "spearman_chart_weighted": spearman["lw"],
            "spearman_n_segments": spearman["n"],
        }
        if name == "rules":
            baseline = losses
        if name in ("data2vec", "cm3p"):
            delta = losses - baseline
            cluster_delta = np.bincount(cluster, weights=delta)
            boot_delta = cluster_delta[boot_indices].sum(axis=1) / boot_size
            row["delta_nll"] = float(delta.mean())
            row["delta_ci_95"] = np.quantile(boot_delta, [0.025, 0.975]).tolist()
        metrics[name] = row
        print(name, row, flush=True)

    case = pd.read_parquet(paths["plays"], columns=["player_id", "beatmap_id", "loss"],
                           filters=[("beatmap_id", "in", [767046, 2327934])])
    case = case.pivot(index="player_id", columns="beatmap_id", values="loss").dropna()
    left, right = case[767046], case[2327934]
    output = {
        "protocol": (
            "Full, common feature coverage, 80/20 by base account, uniform pair sampling without replacement. "
            "nll_all_test evaluates every eligible test comparison; nll and delta_nll use the sampled test pairs."
        ),
        "seed": SEED,
        "l2": L2,
        "sha256": {key: hashlib.file_digest(path.open("rb"), "sha256").hexdigest() for key, path in paths.items()},
        "train_accounts": int(train["player_id_base"].nunique()),
        "test_accounts": int(test["player_id_base"].nunique()),
        "train_pairs": len(train_a),
        "test_pairs": len(test_a),
        "available_train_pairs": full_train,
        "available_test_pairs": full_test,
        "test_charts": len(np.unique(np.r_[test_a, test_b])),
        "case": {"higher_a": int((left < right).sum()), "ties": int((left == right).sum()),
                 "higher_b": int((left > right).sum())},
        "methods": metrics,
    }
    Path(__file__).with_name("full_results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
