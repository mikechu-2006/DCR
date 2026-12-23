"""Size50 post-hoc checks. Refit validation links for each stage and seed subset."""
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_size_eval as study

ev, ROOT = study.ev, study.ROOT
SEEDS = (0, 1, 2)


def run():
    report = ev.job.read(ROOT / "validation.json")
    assert report['complete'] and len(report['audit']) == 15
    frames = ev.p4.ChartCache().frames
    rows = []
    ev.KINDS = ('floor',)
    for mode in ('full', 'dan'):
        ds = ev.p4.evaluation('val', dan=mode == 'dan')
        family = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        folds = list(ev.link.cv.make_folds(ds, family, 'family'))
        for arm in study.ARMS:
            for stage, label in enumerate(('warm', 'joint', 'extension')):
                preds = []
                for seed in SEEDS:
                    file = study.paths(arm, seed)[stage] / 'val_scores.csv'
                    assert ev.train.digest(file) == report['audit'][f'{arm}/{seed}'][stage]['files']['val_scores.csv']
                    preds.append(ev.read_scores(file, ds, frames))
                subsets = [SEEDS]
                if label == 'extension':
                    subsets.extend(combinations(SEEDS, 2))
                for subset in subsets:
                    d, u = np.mean([preds[s] for s in subset], axis=0)
                    assert bool(np.any(u)) == (stage == 2)
                    values, _ = ev.crossfit(ds, folds, d, u)
                    nll, acc = [float(np.average(values[k], weights=ds.weight)) for k in ('floor', 'acc')]
                    if stage == 2 and subset == SEEDS:
                        ref, = [v for v in report['scores'] if v['mode'] == mode and v['arm'] == arm
                                and v['seed'] == 'ensemble']
                        np.testing.assert_allclose([nll, acc], [ref['nll'], ref['acc']], rtol=0, atol=1e-10)
                    rows.append(dict(mode=mode, arm=arm, stage=label,
                                     seeds='+'.join(map(str, subset)), nll=nll, acc=acc))
            print(mode, arm, 'verified', flush=True)
    df = pd.DataFrame(rows)
    keys = ['mode', 'stage', 'seeds']
    base = df[df.arm == 'H-P6'].set_index(keys)[['nll','acc']]
    df = df.join(base, on=keys, rsuffix='_p6', validate='many_to_one')
    df['delta_nll'] = df.nll - df.nll_p6
    df['delta_acc_pp'] = 100 * (df.acc - df.acc_p6)
    assert len(df) == 60 and not df.isna().any().any()
    ev.train.save_file(ROOT / 'sensitivity.csv', lambda p: df.to_csv(p, index=False))
    print(df.pivot(index=['mode','arm'],columns=['stage','seeds'],values='delta_nll').round(6))


if __name__ == '__main__':
    os.umask(0o077)
    with threadpool_limits(limits=1):
        run()
