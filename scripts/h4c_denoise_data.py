#!/usr/bin/env python3
"""Rebuild the fixed-180/.995 H4c cohort and derive repeat-score targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


DRAW_COUNT = 64


def features(left, right):
    """Antisymmetric features of (best ACC, second ACC, record count)."""
    a, a2, an = np.moveaxis(np.asarray(left), -1, 0)
    b, b2, bn = np.moveaxis(np.asarray(right), -1, 0)
    gap = (a - b) * 100
    variability = (np.abs(a - a2) + np.abs(b - b2)) * 100
    return np.stack([np.sign(gap), np.arcsinh(gap), np.arcsinh(gap / (.25 + variability)),
                     np.arcsinh((a2 - b2) * 100), np.log(an / bn)], axis=-1)


def hard(left, right):
    return (1 + np.sign(left - right)) / 2


def h4c(fixed, base, meta, heldout, pretrain):
    train_players = base.loc[base.h4_block.isin(['train', 'val', 'train_player_test_chart']),
                             'player_id_base'].unique()
    test_players = base.loc[base.h4_block.isin(['test', 'test_player_train_chart',
                                               'test_player_val_chart']), 'player_id_base'].unique()
    holdout_mapsets = set(meta.loc[heldout])
    assert not (set(train_players) & set(test_players) or holdout_mapsets & set(meta.loc[pretrain]))
    allowed = set(meta.index[~meta.isin(holdout_mapsets)])
    result = []
    for split in ['train', 'val', 'test']:
        maps = (set(base.loc[base.h4_block.isin([split, f'test_player_{split}_chart']), 'beatmap_id'])
                & allowed) if split != 'test' else heldout
        players = test_players if split == 'test' else train_players
        subset = fixed.loc[fixed.player_id_base.isin(players) & fixed.beatmap_id.isin(maps)].copy()
        if split == 'train':
            train_players = subset.player_id_base.unique()
        subset['split'] = split
        result.append(subset)
    return pd.concat(result, ignore_index=True)


def recreate_rows(fixed, raw_path):
    raw = pd.read_parquet(raw_path, columns=['player_id', 'beatmap_id', 'timestamp', 'loss'])
    first = raw.groupby('player_id', sort=False).timestamp.transform('min')
    raw['player_seg'] = ((raw.timestamp - first) // pd.Timedelta(days=180)).astype('int32')
    raw.rename(columns={'player_id': 'player_id_base'}, inplace=True)
    keys = ['player_id_base', 'player_seg', 'beatmap_id']
    selected = raw.merge(fixed[keys].assign(cell=np.arange(len(fixed), dtype=np.int32)),
                         on=keys, validate='many_to_one')
    return selected.sort_values(['cell', 'loss', 'timestamp'], ignore_index=True)


def equal_budget(acc, starts, counts, rng):
    output = np.empty((len(starts), DRAW_COUNT), dtype=np.float32)
    for lo in range(0, len(starts), 8192):
        part = slice(lo, lo + 8192)
        n = counts[part, None]
        i = rng.integers(n, size=(len(n), DRAW_COUNT))
        j = rng.integers(n - 1, size=i.shape)
        j += (j >= i)
        output[part] = np.maximum(acc[starts[part, None] + i], acc[starts[part, None] + j])
    return output


def date_groups(raw, acc, starts, counts, rng):
    """Partition dates jointly across charts in a segment, with four fixed replications."""
    days = raw.timestamp.to_numpy().astype('datetime64[D]').astype('int64')
    mixed = pd.factorize(pd.MultiIndex.from_arrays([raw.player_id_base, raw.player_seg, days]),
                         sort=False)[0]
    row = raw.cell.to_numpy()
    reps = np.full((4, 2, len(starts), 3), np.nan, dtype=np.float32)
    for rep in reps:
        group = rng.integers(0, 2, size=int(mixed.max()) + 1)[mixed]
        for side, output in enumerate(rep):
            take = np.flatnonzero(group == side)
            cells = row[take]
            first = np.r_[True, cells[1:] != cells[:-1]]
            has_second = first[:-1] & ~first[1:]
            output[:, 2] = np.bincount(cells, minlength=len(counts))
            output[cells[first], 0] = acc[take[first]]
            output[:, 1] = output[:, 0]
            output[cells[:-1][has_second], 1] = acc[take[1:][has_second]]
    return reps


def comparison_indices(df, split, max_pairs, rng):
    """Sample comparisons uniformly, with weights for the record estimand."""
    groups = df.loc[df.split == split].groupby('player_id', sort=False).indices
    rows = np.flatnonzero(df.split.to_numpy() == split)
    blocks = [rows[ix] for ix in groups.values() if len(ix) >= 2]
    sizes = np.array([len(b) for b in blocks])
    comparisons = sizes * (sizes - 1) // 2
    if comparisons.sum() <= max_pairs:
        i, j = np.concatenate([np.stack([b[k] for k in np.triu_indices(len(b), 1)])
                               for b in blocks], axis=1)
        return i, j, np.repeat(2 / (sizes - 1), comparisons)
    group = rng.choice(len(blocks), max_pairs, p=comparisons / comparisons.sum())
    n = sizes[group]
    i = rng.integers(n)
    j = rng.integers(n - 1)
    j += j >= i
    offset = np.r_[0, np.cumsum(sizes[:-1])][group]
    cells = np.concatenate(blocks)
    return cells[i + offset], cells[j + offset], 2 / (n - 1)


def fit_repeats(df, reps, rng):
    i, j, weight = comparison_indices(df, 'train', 1_000_000, rng)
    account = df.player_id_base.to_numpy()[i]
    train_x, train_y, train_w, train_fold = [], [], [], []
    for rep in reps:
        keep = ((rep[:, i, 2] >= 2) & (rep[:, j, 2] >= 2)).all(axis=0)
        a, b, w = i[keep], j[keep], weight[keep]
        for side in (0, 1):
            labels = hard(rep[1 - side, a, 0], rep[1 - side, b, 0])
            train_x.append(features(rep[side, a], rep[side, b]))
            train_y.append(labels)
            train_w.append(w)
            train_fold.append(account[keep] % 3)
    x, y, w = map(np.concatenate, (train_x, train_y, train_w))
    fold = np.concatenate(train_fold)
    if not len(y):
        raise ValueError('no training comparisons have independent repeated targets')
    fits = []
    for k in range(3):
        select = fold != k
        z, target, weight = x[select], y[select], w[select]
        weight = weight / weight.sum()

        def loss(theta):
            logits = z @ theta
            value = weight @ (np.logaddexp(0, logits) - target * logits)
            gradient = z.T @ (weight * (expit(logits) - target))
            return value + .0005 * (theta @ theta), gradient + .001 * theta

        fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
        if not fit.success:
            raise RuntimeError(fit.message)
        fits.append(fit.x.tolist())
    return fits, len(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--processed-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--split-only', action='store_true', help='Write the report cohort without repeat targets')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = args.processed_dir
    fixed = pd.read_parquet(root / 'step1_full_pairbest_fixed180_a995.parquet')
    base = pd.read_parquet(root / 'step1_h4c_base_s1.parquet',
                           columns=['player_id_base', 'beatmap_id', 'h4_block'])
    meta = pd.read_csv(root / 'beatmap_meta_full.csv').set_index('beatmap_id').beatmapset_id
    heldout = np.loadtxt('data2vec_main/splits/holdout/eval_ids.txt', dtype=int)
    pretrain = np.loadtxt('data2vec_main/splits/h4c/pretrain_ids.txt', dtype=int)
    fixed = h4c(fixed, base, meta, heldout, pretrain)
    print(fixed.split.value_counts().to_dict(), flush=True)
    if args.split_only:
        fixed.to_parquet(args.out / 'split.parquet', index=False)
        return
    raw = recreate_rows(fixed, root / 'step0_full.parquet')
    counts = np.bincount(raw.cell, minlength=len(fixed))
    starts = np.r_[0, np.cumsum(counts[:-1])]
    np.testing.assert_array_equal(counts, fixed.n_plays)
    np.testing.assert_array_equal(raw.loss.to_numpy()[starts], fixed.loss.to_numpy())
    np.testing.assert_array_equal(raw.timestamp.to_numpy()[starts], fixed.timestamp.to_numpy())
    acc = (1 - np.exp(raw.loss.to_numpy(dtype=np.float64))).astype(np.float32)
    rng = np.random.default_rng(20261201)
    draws = equal_budget(acc, starts, counts, rng)
    reps = date_groups(raw, acc, starts, counts, rng)
    fits, n_repeated = fit_repeats(fixed, reps, rng)
    print(f'independent comparison draws for soft calibration: {n_repeated}', flush=True)
    train = fixed.split.to_numpy() == 'train'
    full_stats = np.column_stack([acc[starts], acc[starts + 1], counts]).astype(np.float32)
    val_test = np.flatnonzero(~train)
    fixed.to_parquet(args.out / 'split.parquet', index=False)
    np.savez_compressed(args.out / 'targets.npz', stats=full_stats[train], draws=draws[train],
                        folds=fixed.player_id_base.to_numpy()[train] % 3,
                        player=fixed.player_id.to_numpy()[train], chart=fixed.beatmap_id.to_numpy()[train],
                        coefs=np.array(fits))
    np.savez_compressed(args.out / 'repeat_eval.npz', indices=val_test, reps=reps[:, :, val_test])
    (args.out / 'prep.json').write_text(json.dumps({'rows': fixed.split.value_counts().to_dict(),
                                                    'training_repeat_draws': n_repeated,
                                                    'soft_coefs': fits}, indent=2) + '\n')


if __name__ == '__main__':
    main()
