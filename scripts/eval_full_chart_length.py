"""Evaluate continuous S512-L embeddings with the original frozen BT head."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fit_core_readout import pair_arrays
from fit_linear_probe_full_chart import load_npz, whiten
from paired_bootstrap_scores import cluster_labels


SPLITS = ("train", "val", "test")


def read_embeddings(directory: Path, split: str):
    ids, chart, global_, _ = load_npz(directory / f"emb_{split}.npz")
    if len(ids) != len(set(ids)) or not np.isfinite(chart).all():
        raise ValueError(f"invalid chart IDs or vectors in {directory}, {split}")
    if global_ is not None and not np.isfinite(global_).all():
        raise ValueError(f"invalid global vectors in {directory}, {split}")
    return ids, whiten(chart), global_


def read_continuous(directory, split, affected):
    if (directory / f"emb_{split}.npz").exists():
        return read_embeddings(directory, split)
    chart, global_ = [], []
    for bid in affected:
        with np.load(directory / f"chart_{bid}.npz") as patch:
            chart.append(patch["z"])
            global_.append(patch["zg"])
    return affected, whiten(np.stack(chart)), np.stack(global_)


def merge_embeddings(reference_dir, continuous_dir, split, affected):
    ids, ref, ref_global = read_embeddings(reference_dir, split)
    new_ids, new, new_global = read_continuous(continuous_dir, split, affected)
    if set(new_ids) not in (set(ids), set(affected)) or set(affected) - set(ids):
        raise ValueError(f"{split}: expected embeddings for all charts or exactly the affected charts")
    if (ref_global is None) != (new_global is None):
        raise ValueError(f"{split}: global embeddings must be available on both arms")
    old_rows = pd.Index(ids).get_indexer(affected)
    new_rows = pd.Index(new_ids).get_indexer(affected)
    cont = ref.copy()
    cont[old_rows] = new[new_rows]
    cont_global = None
    if ref_global is not None:
        cont_global = ref_global.copy()
        cont_global[old_rows] = new_global[new_rows]
    return ids, ref, cont, ref_global, cont_global


def read_manifest(path: Path, candidate: Path | None = None) -> dict:
    rows = pd.read_parquet(path)
    charts = rows.groupby(["split", "beatmap_id"]).agg(
        parts=("segment_idx", "nunique"), raw_frames=("n_frames", "first")
    )
    if candidate is not None:
        keys = ["split", "beatmap_id"]

        def boundaries(manifest):
            return manifest.sort_values(keys + ["segment_idx"]).groupby(keys).agg(
                starts=("start_frame", tuple), ends=("end_frame", tuple)
            )

        old = boundaries(rows)
        new = boundaries(pd.read_parquet(candidate))
        if not old.index.equals(new.index):
            raise ValueError("candidate manifest changes the chart IDs or splits")
        same_span = all(
            s[0] == u[0] and e[-1] == v[-1]
            for (s, e), (u, v) in zip(old.itertuples(index=False, name=None),
                                     new.itertuples(index=False, name=None))
        )
        if not same_span:
            raise ValueError("candidate manifest changes retained chart intervals")
        charts["changed"] = ((old.starts != new.starts) | (old.ends != new.ends)).reindex(charts.index)
    return {split: charts.loc[split] for split in SPLITS}


def changed_charts(chart_meta):
    return chart_meta["changed"] if "changed" in chart_meta else chart_meta.parts > 1


def score_loss(scores, comparisons, beta):
    a, b, y, _, _ = comparisons
    u = beta * (scores[b] - scores[a])
    return np.logaddexp(0.0, u) - y * u


def estimate(loss, weights, players):
    _, which = np.unique(players, return_inverse=True)
    per_player = np.bincount(which, weights=loss) / np.bincount(which)
    return dict(record=float(np.average(loss, weights=weights)),
                pair=float(loss.mean()), macro=float(per_player.mean()))


def confidence_interval(delta, weights, clusters, seed=0, reps=2000):
    _, which = np.unique(clusters, return_inverse=True)
    mass = np.bincount(which, weights=weights)
    loss = np.bincount(which, weights=delta * weights)
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, reps, 100):
        sample = rng.integers(len(mass), size=(min(100, reps - start), len(mass)))
        values.extend(loss[sample].sum(1) / mass[sample].sum(1))
    return np.quantile(values, [0.025, 0.975]).tolist()


@dataclass
class Comparisons:
    ids: np.ndarray
    arrays: tuple
    clusters: np.ndarray

    @classmethod
    def build(cls, table, ids, cap=0, seed=0, calibration_ids=None):
        table = table.loc[table.beatmap_id.isin(ids)]
        if calibration_ids is not None:
            table = table.loc[table.beatmap_id.isin(calibration_ids)]
        table = table.reset_index(drop=True)
        arrays = pair_arrays(table, {int(bid): i for i, bid in enumerate(ids)}, cap, seed)
        clusters, _ = cluster_labels(table, arrays[-1])
        return cls(ids, arrays, clusters)


def paired_summary(comparisons, chart_meta, ref, candidate, beta_ref, beta_candidate):
    a, b, _, weights, players = comparisons.arrays
    assert np.isfinite(ref).all() and np.isfinite(candidate).all()
    ref_loss = score_loss(ref, comparisons.arrays, beta_ref)
    new_loss = score_loss(candidate, comparisons.arrays, beta_candidate)
    meta = chart_meta.loc[comparisons.ids]
    groups = {"all": np.ones(len(meta), dtype=bool),
              "affected": changed_charts(meta).to_numpy(),
              "raw_over_500s": meta.raw_frames.to_numpy() > 50_000}
    result = {}
    for name, charts in groups.items():
        take = charts[a] | charts[b]
        if not take.any():
            continue
        w = weights[take]
        pairs = players[take]
        clusters = comparisons.clusters[take]
        old = ref_loss[take]
        new = new_loss[take]
        change = new - old
        result[name] = dict(
            pairs=int(take.sum()), charts=int(np.union1d(a[take], b[take]).size),
            accounts=int(np.unique(clusters).size),
            ref=estimate(old, w, pairs), candidate=estimate(new, w, pairs),
            delta_record=float(np.average(change, weights=w)),
            record_ci95=confidence_interval(change, w, clusters),
        )
    return result


def add_input_args(parser):
    parser.add_argument("--v2-emb", type=Path, required=True)
    parser.add_argument("--continuous-emb", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--split-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)


def load_inputs(args):
    manifest = read_manifest(args.manifest, args.candidate_manifest)
    data = {}
    for split in SPLITS:
        meta = manifest[split]
        affected = meta.index[changed_charts(meta)].to_numpy()
        data[split] = merge_embeddings(args.v2_emb, args.continuous_emb, split, affected)
    table = pd.read_parquet(args.split_table)
    return manifest, data, {split: table.loc[table.split == split] for split in SPLITS}


def load_frozen_head(path, train_data, train_table):
    ids, emb, *_ = train_data
    used = np.isin(ids, train_table.beatmap_id.unique())
    mu = emb[used].mean(axis=0)
    sd = emb[used].std(axis=0)
    sd[sd <= 1e-9] = 1.0
    metrics = json.loads((path / "metrics.json").read_text())
    return mu, sd, np.load(path / "w.npy"), float(metrics["beta_val"])


def check_original_scores(head, split, ids, expected):
    stored = pd.read_parquet(head / f"scores_{split}.parquet").set_index("beatmap_id")
    stored = stored.loc[ids, "x"].to_numpy()
    np.testing.assert_allclose(stored, expected, rtol=1e-9, atol=1e-9)


def compare_refit_runs(split_dir, continuous_dir, table, chart_meta, out):
    old_metrics = json.loads((split_dir / "refit.json").read_text())
    new_metrics = json.loads((continuous_dir / "refit.json").read_text())
    old_scores = pd.read_parquet(split_dir / "test_scores.parquet").set_index("beatmap_id")
    new_scores = pd.read_parquet(continuous_dir / "test_scores.parquet").set_index("beatmap_id")
    if not old_scores.index.equals(new_scores.index) or not old_scores.columns.equals(new_scores.columns):
        raise ValueError("refit runs must use the same test charts and head names")
    pairs = Comparisons.build(table, old_scores.index.to_numpy())
    result = {}
    for head in old_scores:
        result[head] = paired_summary(
            pairs, chart_meta, old_scores[head].to_numpy(), new_scores[head].to_numpy(),
            old_metrics["heads"][head]["beta"], new_metrics["heads"][head]["beta"],
        )
    (out / "refit_length_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser)
    parser.add_argument("--v2-head", type=Path, required=True)
    parser.add_argument("--compare-refits", nargs=2, type=Path, metavar=("SPLIT", "CONTINUOUS"))
    args = parser.parse_args()
    meta, data, table = load_inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.compare_refits:
        compare_refit_runs(*args.compare_refits, table["test"], meta["test"], args.out)
        return
    mu, sd, w, beta = load_frozen_head(args.v2_head, data["train"], table["train"])
    result = {"v2_head": str(args.v2_head), "beta": beta}
    for split, (ids, ref, continuous, *_globals) in data.items():
        prior = ((ref - mu) / sd) @ w
        check_original_scores(args.v2_head, split, ids, prior)
        current = ((continuous - mu) / sd) @ w
        pd.DataFrame({"beatmap_id": ids, "split_v2": prior, "continuous": current}).to_parquet(
            args.out / f"{split}_scores.parquet", index=False
        )
        if split != "train":
            pairs = Comparisons.build(table[split], ids)
            result[split] = paired_summary(pairs, meta[split], prior, current, beta, beta)
    (args.out / "fixed_head.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
