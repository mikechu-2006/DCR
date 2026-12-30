"""Evaluate the query-decoder readout on S24 A2-160-P0 and C640."""
import argparse
import itertools
import os
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_factor_eval as ev,
    cnn_sv35_front as front,
    cnn_sv35_front_candidates as candidates,
    cnn_sv35_front_query as query,
    cnn_sv35_front_query_train as t,
    cnn_sv35_front_scales_eval as old,
    cnn_sv35_residual90_eval as base_eval,
    cnn_sv35_s24_train as s24,
)

ROOT = t.ROOT
OUT = ROOT / 'front_query'
STAGES = ('warm', 'joint', 'extension', 'budget')
SEEDS = (0, 1, 2)
OLD = ('H60', 'A2-160', 'P0', 'A2-160-P0', 'S8', 'C640')
NEW = t.STRUCTURES
ARMS = OLD + NEW
COMPARE = [
    ('A2-160-P0-Q', 'A2-160-P0'),
    ('A2-160-P0-Q', 'A2-160'),
    ('A2-160-P0-Q', 'H60'),
    ('C640-Q', 'C640'),
    ('C640-Q', 'H60'),
    ('C640-Q', 'S8'),
    ('A2-160-P0', 'H60'),
    ('A2-160-P0', 'A2-160'),
    ('C640', 'S8'),
]
read, sha = t.job.read, t.train.digest
base_eval.COMPARE = COMPARE


def path(arm, seed, stage):
    base = ROOT if arm == 'H60' else ROOT / arm
    if stage == 'budget':
        return base / 'to90' / str(seed)
    if stage == 'extension':
        return base / 'D/bt' / str(seed)
    return base / 'D/A' / str(seed) / stage


def sources():
    return {
        Path(t.__file__).name: sha(Path(t.__file__)),
        Path(query.__file__).name: sha(Path(query.__file__)),
        Path(front.__file__).name: sha(Path(front.__file__)),
        Path(candidates.__file__).name: sha(Path(candidates.__file__)),
    }


def audit(arm, seed, stage):
    if arm in OLD:
        return old.audit(arm, seed, stage)
    folder = path(arm, seed, stage)
    result = read(folder / 'result.json')
    cfg = result['config']
    assert cfg == read(folder / 'config.json') and t.job.check(folder, cfg)
    assert {'val_scores.csv', 'final.pt'} <= result['files'].keys()
    ref = read(path('H60', seed, stage) / 'config.json')
    for k in (
        'sources', 'events', 'protocol', 'steps', 'offset', 'total_views',
        'scale', 'stats', 'train_rows', 'precision', 'max_frames', 'end_lr',
        'power', 'od_input', 'jitter', 'random_mirror', 'phase_ms',
        'mirror_prob', 'sv', 'target', 'variant', 'arm', 'stage', 'seed',
        'period_rule', 'sampling_arm', 'ln_half', 'sigma_ms', 'objective',
        'warmup', 's24_source', 's24_manifest', 'plan', 'schedule',
    ):
        assert cfg[k] == ref[k], (arm, seed, stage, k)
    spec = t.SPECS[arm]
    assert cfg['structure'] == arm
    assert cfg['pre_dilations'] == spec['pre']
    assert cfg['post_dilations'] == spec['post'] == []
    assert cfg['near_dilation'] == spec['near']
    assert cfg['front_radius_ms'] == 60 + 20 * sum(spec['pre'])
    assert cfg['attention_radius'] == 1371
    assert cfg['arch_sources'] == sources()
    assert cfg['query_decoder'] == t.fields(arm)['query_decoder']
    assert cfg['s24_manifest'] == sha(ROOT / 'plans/plans.json')
    assert cfg['s24_source'] == sha(Path(s24.__file__))
    if stage == 'warm':
        assert 'parent' not in cfg
    else:
        parent = read(path(arm, seed, STAGES[STAGES.index(stage) - 1]) / 'result.json')
        assert (cfg['parent'] == parent['files']['final.pt']
                and cfg['parent_state'] == parent['state'])
    if stage == 'budget':
        assert cfg['initial'] == parent['state'] and cfg['link_init'] == parent['link']
        assert cfg['to90_source'] == sha(Path(t.__file__))
        assert cfg['to90_manifest'] == sha(ROOT / 'to90/plans/plans.json')
        assert cfg['parent_schedule'] == ref['parent_schedule']
    net = t.model(arm)(cfg['arm'], seed, dict(mean=[0.] * 20, std=[1.] * 20))
    if stage in ('extension', 'budget'):
        t.f.attach(net)
    assert sum(p.numel() for p in net.parameters()) == cfg['parameters']
    ck = torch.load(folder / 'final.pt', map_location='cpu', weights_only=True)
    assert ck['config'] == cfg and all(torch.isfinite(v).all() for v in ck['model'].values())
    net.load_state_dict(ck['model'])
    assert t.job.rf.old.state_digest(net) == result['state']
    if stage in ('extension', 'budget'):
        assert ck['model']['link'].tolist() == result['link'] and result['link'][1] == 0
    return dict(
        files=result['files'], state=result['state'], seconds=result['seconds'],
        gpu=result['runtime']['gpu'], pairs=cfg['total_views'],
    )


def evaluate(stage, arms, mode, frames):
    ds = ev.p4.evaluation('val', dan=mode == 'dan')
    fam = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(ev.link.cv.make_folds(ds, fam, 'family'))
    fields, rank, stability, params = {}, {}, {}, {}
    for arm in arms:
        raw = np.stack([
            ev.read_scores(path(arm, s, stage) / 'val_scores.csv', ds, frames)
            for s in SEEDS
        ])
        assert np.isfinite(raw).all()
        d, u = raw.transpose(1, 0, 2)
        assert (stage in ('extension', 'budget')) == bool(np.any(u))
        rank[arm] = dict(enumerate(d))
        pred = np.sign(d[:, ds.ib] - d[:, ds.ia])
        fields[arm + '.disagree'] = np.mean(
            [pred[i] != pred[j] for i, j in itertools.combinations(SEEDS, 2)], axis=0
        )
        avg = raw.mean(0)
        scores = {str(s): raw[s] for s in SEEDS}
        scores['ensemble'] = avg
        stat = stability[arm] = {}
        if np.any(u):
            scores['d_only'] = (avg[0], np.zeros_like(avg[1]))
            stat['u_corr'] = np.corrcoef(u)[np.triu_indices(3, 1)].tolist()
        for label, score in scores.items():
            key = arm + '.' + label
            losses, fits = ev.crossfit(ds, folds, *score)
            params[key] = fits['floor']
            fields[key + '.nll'] = losses['floor']
            fields[key + '.acc'] = losses['acc']
        for key in ('nll', 'acc'):
            stack = np.stack([fields[f'{arm}.{i}.{key}'] for i in SEEDS])
            fields[f'{arm}.mean.{key}'] = stack.mean(0)
            means = np.average(stack, axis=1, weights=ds.weight)
            stat[key + '_sd'] = float(means.std(ddof=1))
            stat[key + '_worst'] = float(means.max() if key == 'nll' else means.min())
    masks = {'all': np.ones(len(ds.y), bool)}
    if mode == 'full':
        out_consensus = ev.consensus(ds, rank)
        masks.update({
            k: v for k, v in ev.length.duration_masks(
                ds, [frames[i] for i in ds.ids]
            ).items() if k in ev.length.CELLS
        })
    else:
        out_consensus = None
        masks['near'] = ev.link.target.near_threshold(ds)
    out = dict(
        stability=stability, params=params,
        groups={k: base_eval.summarize(ds, fam, fields, m, arms, k in ('all', 'near'))
                for k, m in masks.items()},
    )
    if out_consensus is not None:
        out['consensus10'] = out_consensus
    metrics = out['groups']['all']['metrics']
    old_file = ROOT / 'front_scales' / f'validation.{stage}.json'
    if old_file.exists():
        old_data = read(old_file)
        old_metrics = old_data[mode]['groups']['all']['metrics']
        for arm in OLD:
            if arm in arms:
                for suffix in ('ensemble.nll', 'ensemble.acc', 'disagree'):
                    np.testing.assert_allclose(
                        metrics[f'{arm}.{suffix}'], old_metrics[f'{arm}.{suffix}'],
                        rtol=0, atol=1e-9)
    print(stage, mode, {
        arm: [round(metrics[arm + '.' + k], 7)
              for k in ('ensemble.nll', 'ensemble.acc', 'disagree')]
        for arm in arms
    }, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--arms', choices=ARMS, nargs='+')
    args = parser.parse_args()
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    ev.KINDS = ('floor',)
    frames = ev.p4.ChartCache().frames
    stages = [args.stage] if args.stage else STAGES
    for stage in stages:
        arms = args.arms or (
            list(OLD) + [arm for arm in NEW
                         if all((path(arm, s, stage) / 'result.json').exists()
                                for s in SEEDS)]
        )
        if not any(arm in NEW for arm in arms):
            print(stage, 'waiting for completed structures', flush=True)
            continue
        proof = {f'{a}.{i}': audit(a, i, stage) for a in arms for i in SEEDS}
        result = dict(split='val', stage=stage, arms=arms, seeds=SEEDS,
                      script=sha(__file__), proof=proof)
        for mode in ('full', 'dan'):
            result[mode] = evaluate(stage, arms, mode, frames)
        t.train.dump(OUT / f'validation.{stage}.json', result)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
