"""Test-only evaluation of S24 H60 and A2-160 with locked validation calibration."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4
from scripts import cnn_sv35_combo92_export as held
from scripts import cnn_sv35_front_scales_train as t
from scripts.cnn_sv35_train import NoSV

ROOT = t.ROOT
OUT = ROOT / 'front_scales' / 'test'
ARMS = ('H60', 'A2-160')
SEEDS = (0, 1, 2)


def folder(arm, seed):
    base = ROOT if arm == 'H60' else ROOT / arm
    return base / 'to90' / str(seed)


def build(arm, seed):
    stats = t.job.read(t.f.exp.base.moments.STATS)
    net = NoSV('H60', seed, stats) if arm == 'H60' else t.model('A2-160')('H60', seed, stats)
    t.f.attach(net)
    src = folder(arm, seed)
    row = t.job.read(src / 'result.json')
    cfg = row['config']
    assert cfg == t.job.read(src / 'config.json') and t.job.check(src, cfg)
    ck = torch.load(src / 'final.pt', map_location='cpu', weights_only=True)
    assert ck['config'] == cfg
    net.load_state_dict(ck['model'])
    assert t.job.rf.old.state_digest(net) == row['state']
    return net, src, row


def score():
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(
        min(1., 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    t.job.DEVICE = device
    charts = p4.chart_table().sort_index()
    stats = t.job.read(t.f.exp.base.moments.STATS)
    scale = stats['scaler']
    od = ((charts.od - scale['mean']) / scale['std']).astype(np.float32).to_dict()
    cache = held.Heldout(charts)
    inputs = t.job.rf.old.Inputs(cache, od)
    val_ids = charts.index[charts.split == 'val'].tolist()
    test_ids = charts.index[charts.split == 'test'].tolist()
    assert len(test_ids) == 1292
    for arm in ARMS:
        for seed in SEEDS:
            net, src, row = build(arm, seed)
            net.to(device).eval()
            with torch.inference_mode():
                valid = t.f.exp.predictions(net, inputs, val_ids)
            ref = pd.read_csv(src / 'val_scores.csv', float_precision='round_trip')
            np.testing.assert_array_equal(ref.beatmap_id, val_ids)
            diff = float(np.max(np.abs(valid - ref[['score', 'u']].to_numpy())))
            print('val replay', arm, seed, 'max_diff', diff, flush=True)
            assert diff <= 1e-4, (arm, seed, diff)
            with torch.inference_mode():
                scores = t.f.exp.predictions(net, inputs, test_ids)
            frame = pd.DataFrame(dict(
                beatmap_id=test_ids, score=scores[:, 0], u=scores[:, 1],
                n_frames=[cache.frames[i] for i in test_ids],
            ))
            dest = OUT / arm / str(seed)
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / 'test_scores.csv'
            t.train.save_file(path, lambda tmp: frame.to_csv(tmp, index=False))
            t.train.dump(dest / 'meta.json', dict(
                arm=arm, seed=seed, checkpoint=row['files']['final.pt'],
                val=row['files']['val_scores.csv'], test=t.train.digest(path),
                mass=held.MASS_SHA, charts=len(test_ids), val_replay_max=diff,
                source=t.train.digest(__file__), runtime=t.job.runtime(),
            ))
            print('wrote', arm, seed, len(test_ids), flush=True)
            del net


def evaluate():
    from scripts import cnn_sv35_factor_eval as ev
    from scripts import cnn_sv35_period_c_link as link
    validation = ROOT / 'front_scales' / 'validation.budget.json'
    val = t.job.read(validation)
    frames = p4.ChartCache().frames
    ev.KINDS = ('floor',)
    out = dict(
        split='test', protocol=p4.PROTOCOL, arms=list(ARMS), seeds=list(SEEDS),
        validation=t.train.digest(validation),
        script=t.train.digest(__file__), locked='full validation fit per arm',
        modes={},
    )
    for mode in ('full', 'dan'):
        ds = p4.evaluation('test', dan=mode == 'dan')
        assert len(ds.y) == (788061 if mode == 'full' else 288509)
        fam = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        fields, params, by_seed = {}, {}, {}
        for arm in ARMS:
            raw = np.stack([
                ev.read_scores(OUT / arm / str(s) / 'test_scores.csv', ds, frames)
                for s in SEEDS
            ])
            d, u = raw.mean(axis=0)
            x, y = link.po.oriented(d, u, ds.ia, ds.ib, ds.y)
            par = val[mode]['params'][f'{arm}.ensemble']['all']
            params[arm] = par
            fields[f'{arm}.ensemble.nll'] = link.losses(x, y, np.asarray(par))
            fields[f'{arm}.ensemble.acc'] = (
                (1 + np.sign(d[ds.ib] - d[ds.ia])) / 2 == ds.y
            ).astype(float)
            by_seed[arm] = {}
            for s in SEEDS:
                x_s, y_s = link.po.oriented(raw[s][0], raw[s][1], ds.ia, ds.ib, ds.y)
                par_s = val[mode]['params'][f'{arm}.{s}']['all']
                by_seed[arm][str(s)] = dict(
                    nll=float(np.average(link.losses(x_s, y_s, np.asarray(par_s)), weights=ds.weight)),
                    acc=float(np.average(
                        ((1 + np.sign(raw[s][0][ds.ib] - raw[s][0][ds.ia])) / 2 == ds.y),
                        weights=ds.weight)),
                )
        metrics = {k: float(np.average(v, weights=ds.weight)) for k, v in fields.items()}
        pairs = [
            (f'A2-160.ensemble.nll', f'H60.ensemble.nll'),
            (f'A2-160.ensemble.acc', f'H60.ensemble.acc'),
        ]
        delta = {a + '-' + b: metrics[a] - metrics[b] for a, b in pairs}
        account95 = ev.length.account_intervals(ds.account, ds.weight, fields, pairs, 2000)
        leave = ev.length.leave_family(fam[ds.ia], fam[ds.ib], ds.weight, fields, pairs)
        out['modes'][mode] = dict(
            pairs=len(ds.y), metrics=metrics, delta=delta, params=params,
            account95=account95, leave_family=leave, by_seed=by_seed,
        )
        print(mode, metrics, {k: round(v, 6) for k, v in delta.items()}, flush=True)
    t.train.dump(ROOT / 'front_scales' / 'test.json', out)
    print('wrote', ROOT / 'front_scales' / 'test.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('score', 'evaluate'))
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == 'score':
        score()
    else:
        with torch.inference_mode():
            evaluate()
