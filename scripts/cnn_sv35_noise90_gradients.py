"""Counterfactual B and C gradients on the same frozen Old50 scores and training draws."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_noise90_train as run


def compare(seed):
    src = run.old.ROOT / 'V' / str(seed)
    start = run.job.read(run.ROOT / 'init.json')[str(seed)]
    parent = run.job.read(src / 'result.json')
    scores = src / 'train_scores.csv'
    draws = run.exp.schedule.unpack(run.old.PLAN / f'Old90{seed}.npz')
    assert run.train.plan_digest(draws) == start['plan']
    assert run.train.digest(scores) == start['train_scores'] == parent['files'][scores.name]
    tbl = pd.read_csv(scores, float_precision='round_trip').set_index('beatmap_id', verify_integrity=True)
    ids = np.concatenate([np.asarray(g)[np.stack((i, j), 1)] for g, i, j, _, _ in draws])
    i, j = tbl.index.get_indexer(ids.ravel()).reshape(-1, 2).T
    assert i.min() >= 0 and j.min() >= 0
    w = np.concatenate([a[4] for a in draws]).astype(float)
    y = np.concatenate([a[3] for a in draws]).astype(float)
    d, u = tbl.score.to_numpy(), tbl.u.to_numpy()
    gap = d[j] - d[i]
    scale = np.sqrt((np.exp(2*u[i]) + np.exp(2*u[j])) / 2)
    reverse = (gap * (y - .5)) < 0
    raw = torch.tensor(gap, requires_grad=True)
    stats = {}
    for arm, params in [('B', parent['link']), ('C', start['link'])]:
        logits, _ = run.exp.link_logits(raw / torch.tensor(scale), arm, torch.tensor(params, dtype=raw.dtype))
        nll = binary_cross_entropy_with_logits(logits, torch.tensor(y), reduction='sum')
        stats[arm] = torch.autograd.grad(nll, raw)[0].abs().numpy()
    result = {}
    regions = {'all': np.ones(len(w), bool), 'lt1': abs(gap)<1, '1to3': (abs(gap)>=1)&(abs(gap)<3),
               '3to6': (abs(gap)>=3)&(abs(gap)<6), 'ge6': abs(gap)>=6}
    for key, region in regions.items():
        mask = region & reverse
        result[key] = dict(weight=float(w[region].sum()/w.sum()), reversed_pairs=int(mask.sum()),
                           reverse_rate=float(w[mask].sum()/w[region].sum()),
                           **{a: float(np.average(val[mask], weights=w[mask])) for a,val in stats.items()})
    return result


if __name__ == '__main__':
    os.umask(0o077)
    report = {str(s):compare(s) for s in range(3)}
    run.train.dump(run.ROOT / 'gradients.json',report)
    for key in report['0']:
        a,b,c = [np.mean([seed[key][f] for seed in report.values()]) for f in ('reverse_rate','B','C')]
        print(key, f'reverse {a:.5%} B {b:.6f} C {c:.6f} C/B {c/b:.4f}')
