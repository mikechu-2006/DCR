#!/usr/bin/env python3
"""Fit the same nonlinear DCR chart head to three label arms with frozen features."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from h4c_denoise_data import comparison_indices, hard
from h4c_denoise_train import Targets
from step2_chart_encoder import ChartHead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--embeddings', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pair-views', type=int, default=1_000_000)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    ds = pd.read_parquet(args.data / 'split.parquet')
    targets = Targets(args.data / 'targets.npz')
    embeds = pd.read_parquet(args.embeddings).set_index('beatmap_id').sort_index()
    x = np.stack(embeds.embedding).astype(np.float32)
    is_train = embeds.index.isin(ds.loc[ds.split == 'train', 'beatmap_id'])
    x = torch.from_numpy((x - x[is_train].mean(axis=0)) /
                         np.maximum(x[is_train].std(axis=0), 1e-6))
    ds.loc[~ds.beatmap_id.isin(embeds.index), 'split'] = 'unscored'
    map_index = embeds.index.get_indexer(ds.beatmap_id)
    train_pos = np.full(len(ds), -1, dtype=np.int64)
    for idx in np.flatnonzero(ds.split.to_numpy() == 'train'):
        row = ds.iloc[idx]
        train_pos[idx] = targets.indices[(row.player_id, row.beatmap_id)]
    output = pd.DataFrame({'beatmap_id': embeds.index})
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        i, j, weights = comparison_indices(ds, 'train', args.pair_views, rng)
        hard_target = hard(-ds.loss.to_numpy()[i], -ds.loss.to_numpy()[j])
        for arm in ('best', 'equal2', 'repeat'):
            torch.manual_seed(seed)
            model = ChartHead(x.shape[1], hid=256, dropout=.1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.05)
            totals = []
            for start in range(0, len(i), 512):
                batch = slice(start, start + 512)
                left = i[batch]
                right = j[batch]
                if arm == 'best':
                    y = hard_target[batch]
                else:
                    y = targets.labels(arm, train_pos[left], train_pos[right])
                ids, reverse = np.unique(np.r_[map_index[left], map_index[right]],
                                         return_inverse=True)
                output_charts = model(x[ids]).reshape(-1)
                a, b = np.split(reverse, 2)
                w = torch.from_numpy(weights[batch]).float()
                loss = F.binary_cross_entropy_with_logits(output_charts[b] - output_charts[a],
                                                          torch.from_numpy(y).float(), weight=w,
                                                          reduction='sum') / w.sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                totals.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                output[f'{arm}_seed{seed}'] = model(x).reshape(-1).numpy()
            print(f'{arm} seed={seed} views={len(i)} steps={len(totals)} '
                  f'last_100_train_loss={np.mean(totals[-100:]):.6f}', flush=True)
    output.to_parquet(args.out, index=False)


if __name__ == '__main__':
    main()
