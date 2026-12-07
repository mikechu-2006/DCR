#!/usr/bin/env python3
"""Paired cold-chart evaluation against best scores and separate-day replays."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from h4c_denoise_data import comparison_indices, hard


def link(delta, labels, weight):
    def derivative(beta):
        return weight @ (delta * (expit(beta * delta) - labels))

    if derivative(0) >= 0:
        return 0.
    return brentq(derivative, 0, 1000) if derivative(1000) > 0 else 1000.


def bootstrap(a, m1, m2, weight, differences, reps=600):
    _, acc = np.unique(a, return_inverse=True)
    _, mapsets = np.unique(np.r_[m1, m2], return_inverse=True)
    left, right = np.split(mapsets, 2)
    distinct = left != right
    rng = np.random.default_rng(20261201)
    sampled = []
    weighted_diff = np.ascontiguousarray(weight[:, None] * differences)
    for _ in range(reps):
        accounts = rng.poisson(1, size=acc.max() + 1)
        map_weights = rng.poisson(1, size=mapsets.max() + 1)
        counts = accounts[acc] * map_weights[left] * np.where(distinct, map_weights[right], 1)
        total = counts @ weight
        if total:
            sampled.append((counts @ weighted_diff) / total)
    return np.quantile(sampled, [.025, .975], axis=0).T


def run(split_table, replay_path, score_table, eval_split):
    rng = np.random.default_rng(0)
    ds = pd.read_parquet(split_table)
    meta = pd.read_csv('data/processed/beatmap_meta_full.csv').set_index('beatmap_id')
    names = list(score_table.columns)
    score = score_table.reindex(ds.beatmap_id).to_numpy()
    acc = 1 - np.exp(ds.loss.to_numpy(dtype=float))
    account = ds.player_id_base.to_numpy()
    mapset = meta.loc[ds.beatmap_id, 'beatmapset_id'].to_numpy()
    i, j, w = comparison_indices(ds, 'val', 100_000_000, rng)
    keep = np.isfinite(score[i]).all(axis=1) & np.isfinite(score[j]).all(axis=1)
    delta = score[j[keep]] - score[i[keep]]
    labels = hard(acc[i[keep]], acc[j[keep]])
    beta = np.array([link(d, labels, w[keep]) for d in delta.T])

    eval_rows = ds.copy()
    uncovered = ~np.isfinite(score).all(axis=1)
    eval_rows.loc[uncovered, 'split'] = 'unscored'
    i, j, w = comparison_indices(eval_rows, eval_split, 100_000_000, rng)
    y = hard(acc[i], acc[j])
    base_count = len(i)

    def summarize(i, j, w, y):
        logits = (score[j] - score[i]) * beta
        losses = np.logaddexp(0, logits) - y[:, None] * logits
        base = [names.index('best_' + name.split('_', 1)[1]) for name in names]
        differences = losses - losses[:, base]
        arms = sorted({name.split('_', 1)[0] for name in names} - {'best'})
        by_arm = np.column_stack([differences[:, [n.startswith(arm + '_') for n in names]].mean(axis=1)
                                  for arm in arms])
        names_with_means = names + [arm + '_mean_delta' for arm in arms]
        deltas = np.column_stack([differences, by_arm])
        ci = bootstrap(account[i], mapset[i], mapset[j], w, deltas)
        ci_by_arm = {name: {'delta': float(np.average(d, weights=w)), 'mapset_account_interval': c.tolist()}
                     for name, d, c in zip(names_with_means[len(names):], by_arm.T, ci[len(names):], strict=True)}
        point = np.average(losses, axis=0, weights=w)
        change = np.average(differences, axis=0, weights=w)
        return {'comparison_draws': len(i), 'accounts': len(np.unique(account[i])),
                'mapsets': len(np.unique(np.r_[mapset[i], mapset[j]])),
                'seed_mean_deltas': ci_by_arm,
                'models': {n: {'record_nll': v, 'delta_from_seed_matched_best': d,
                               'mapset_account_interval': c.tolist()}
                           for n, v, d, c in zip(names, point, change, ci[:len(names)], strict=True)}}

    with np.load(replay_path) as data:
        reps = data['reps']
        record_position = np.full(len(ds), -1, dtype=np.int64)
        record_position[data['indices']] = np.arange(reps.shape[2])
    a, b = record_position[i], record_position[j]
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError('independent replay evaluation covers only val/test')
    rep_i, rep_j, rep_w, rep_y = [], [], [], []
    eligible = np.zeros(len(i), dtype=bool)
    for rep in reps:
        keep = ((rep[:, a, 2] >= 2) & (rep[:, b, 2] >= 2)).all(axis=0)
        label_a = hard(rep[0, a[keep], 0], rep[0, b[keep], 0])
        label_b = hard(rep[1, a[keep], 0], rep[1, b[keep], 0])
        rep_i.append(i[keep]); rep_j.append(j[keep]); rep_w.append(w[keep])
        rep_y.append((label_a + label_b) / 2)
        eligible |= keep
    outputs = {'beta_from_best_validation': dict(zip(names, beta.tolist(), strict=True)),
               'best_score': summarize(i, j, w, y),
               'repeats': summarize(*map(np.concatenate, (rep_i, rep_j, rep_w, rep_y))),
               'repeat_unique_comparisons': int(eligible.sum()),
               'repeat_weight_share': float(w[eligible].sum()/w.sum()),
               'best_comparisons': base_count}
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['val','test'], default='test')
    args = parser.parse_args()
    scores = pd.read_parquet(args.scores).set_index('beatmap_id')
    result = run(args.data/'split.parquet', args.data/'repeat_eval.npz', scores, args.split)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
