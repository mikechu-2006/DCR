#!/usr/bin/env python3
"""Apply experimental train-only targets at the existing DCR rank entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from h4c_denoise_data import features


class Targets:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.stats = data['stats']
            self.draws = data['draws']
            self.coefs = data['coefs'][data['folds']]
            self.indices = {(int(p), int(c)): i
                            for i, (p, c) in enumerate(zip(data['player'], data['chart'], strict=True)) }

    def labels(self, arm, left, right):
        if arm == 'equal2':
            gap = self.draws[left] - self.draws[right]
            return (1 + np.sign(gap).mean(axis=1)) / 2
        if arm == 'repeat':
            logits = np.einsum('ij,ij->i', features(self.stats[left], self.stats[right]),
                               self.coefs[left])
            return expit(logits)
        raise ValueError(arm)


def main():
    import step2_chart_encoder as encoder

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=['best', 'equal2', 'repeat'])
    parser.add_argument('--targets', type=Path, required=True)
    args, rest = parser.parse_known_args()
    if args.arm != 'best':
        targets = Targets(args.targets)
        original = encoder.pair_targets

        def pair_targets(rows):
            i, j, labels = original(rows)
            indices = np.array([targets.indices[(r['player'], r['chart'])] for r in rows])
            soft = targets.labels(args.arm, indices[i.numpy()], indices[j.numpy()])
            assert np.all(np.isfinite(soft)) and np.all((0 <= soft) & (soft <= 1))
            return i, j, torch.from_numpy(soft).to(dtype=labels.dtype)

        encoder.pair_targets = pair_targets
    print(f'[denoise] arm={args.arm} targets={args.targets}', flush=True)
    return encoder.main(rest)


if __name__ == '__main__':
    sys.exit(main())
