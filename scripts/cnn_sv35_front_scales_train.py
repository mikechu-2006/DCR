"""Train the first batch of S24 architecture ablations: five structures, three seeds."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_front as front,
    cnn_sv35_front_candidates as candidates,
    cnn_sv35_s24_train as s24,
)
from scripts.cnn_sv35_train import NoSV as BaseNoSV

f = s24.f
job, train = s24.job, s24.train
ROOT = s24.ROOT
TAIL = ROOT / 'to90/plans'
STRUCTURES = ('A2-160', 'P0', 'A2-160-P0', 'S8', 'C640')
PARAMS = {'A2-160': 578373, 'P0': 354885, 'A2-160-P0': 354885,
          'S8': 429381, 'C640': 429381}
SPECS = {
    'A2-160': dict(pre=[1, 2, 4, 8, 16, 32], post=[1, 2, 4, 8, 16, 32], near=8),
    'P0': dict(pre=[1, 2, 4, 8, 16, 32], post=[], near=0),
    'A2-160-P0': dict(pre=[1, 2, 4, 8, 16, 32], post=[], near=8),
    'S8': dict(pre=[1, 2, 3, 5, 7, 10, 15, 20], post=[], near=0),
    'C640': dict(pre=[1, 1, 2, 2, 3, 4, 8, 8], post=[], near=0),
}


def model(name):
    if name == 'A2-160':
        def build(arm, seed, stats):
            net = BaseNoSV(arm, seed, stats)
            for block, rate in zip(net.local.blocks, net.dilations, strict=True):
                if rate >= 16:
                    block.temporal = candidates.MultiRate(block.temporal, (rate, 8))
            return net
    else:
        def build(arm, seed, stats):
            return candidates.build(arm, seed, stats, name=name)
    return build


def fields(name):
    spec = SPECS[name]
    return dict(
        structure=name,
        pre_dilations=list(spec['pre']),
        post_dilations=list(spec['post']),
        near_dilation=spec['near'],
        front_radius_ms=60 + 20 * sum(spec['pre']),
        attention_radius=1371,
        arch_sources={
            Path(path).name: train.digest(path)
            for path in (__file__, front.__file__, candidates.__file__)
        },
    )


def contexts(name, seed):
    early, late = s24.prepare(seed)
    extra = fields(name)
    for ctx in (early, late):
        ctx[-1].update(extra)
    return early, late


def early_stages(name, seed, early):
    root = ROOT / name
    with (patch.object(f.exp.base, 'NoSV', model(name)),
          patch.object(f.exp, 'ROOT', root / 'D')):
        for stage in ('warm', 'joint'):
            net, cfg, draws = f.exp.build(early, 'A', stage)
            folder = f.exp.folder_for('A', seed, stage)
            with job.lock(folder):
                if job.check(folder, cfg):
                    continue
                train.dump(folder / 'config.json', cfg)
                net.to(job.DEVICE)
                opt = train.optimizer_for(net, stage)
                with (f.exp.aug.views(early[0].cache, draws, cfg),
                      patch.object(job, 'finish', f.exp.finish)):
                    job.fit(early, net, opt, folder, cfg, draws, include_train=False)
                assert job.check(folder, cfg) and early[0].cache.step is None
                print('Verified', name, seed, stage, flush=True)
                del net, opt


def extension_stage(name, seed, late):
    root = ROOT / name
    with (patch.object(f.exp.base, 'NoSV', model(name)),
          patch.object(f, 'parent_folder', lambda arm, s: root / 'D/A' / str(s) / 'joint'),
          patch.object(f, 'context', lambda arm, s: late),
          patch.object(f, 'folder', lambda arm, s, objective: root / 'D/bt' / str(s))):
        f.run('D', seed, 'bt')


def tail_build(name, seed, early, late):
    root = ROOT / name
    src = root / 'D/bt' / str(seed)
    parent = job.read(src / 'result.json')
    cfg = parent['config']
    assert all(cfg[k] == v for k, v in late[-1].items())
    assert cfg['target'] == 50 and cfg['objective'] == 'bt' and job.check(src, cfg)
    assert cfg['parent'] == train.digest(root / 'D/A' / str(seed) / 'joint' / 'final.pt')
    ck = torch.load(src / 'final.pt', map_location='cpu', weights_only=True)
    net = model(name)('H60', seed, late[4])
    f.attach(net)
    net.load_state_dict(ck['model'])
    assert ck['config'] == cfg and job.rf.old.state_digest(net) == parent['state']
    assert net.link.tolist() == parent['link'] and parent['link'][1] == 0
    meta = job.read(TAIL / 'plans.json')
    ref = meta['plans'][str(seed)]
    path = TAIL / f'{seed}.npz'
    assert train.digest(path) == ref['sha256'] and meta['train'] == cfg['train_rows']
    draws = f.exp.schedule.unpack(path)
    assert len(draws) == 7042 and train.plan_digest(draws) == ref['digest']
    assert {i for row in draws for i in row[0]}.issubset(late[1]['train'])
    assert ref['offset'] == cfg['offset'] + cfg['steps']
    assert sum(len(row[3]) for row in draws) + cfg['total_views'] == ref['total']
    parent_schedule = train.plan_digest(early[3] + late[3])
    assert parent_schedule == ref['prefix']
    info = dict(
        cfg, stage='budget', target=90, steps=len(draws), offset=ref['offset'],
        total_views=ref['total'], parent=parent['files']['final.pt'],
        parent_state=parent['state'], initial=parent['state'],
        link_init=parent['link'], plan=ref['digest'], schedule=ref['digest'],
        parent_schedule=parent_schedule, to90_source=train.digest(__file__),
        to90_manifest=train.digest(TAIL / 'plans.json'), structure=name,
    )
    return net, info, draws


def tail_stage(name, seed, early, late):
    root = ROOT / name
    net, info, draws = tail_build(name, seed, early, late)
    with (patch.object(f, 'context', return_value=late),
          patch.object(f, 'build', return_value=(net, info, draws)),
          patch.object(f, 'folder', return_value=root / 'to90' / str(seed))):
        f.run('D', seed, 'bt')


def run(name, seed, check=False):
    if name not in STRUCTURES:
        raise ValueError(name)
    early, late = contexts(name, seed)
    if check:
        with patch.object(f.exp.base, 'NoSV', model(name)):
            _, cfg, draws = f.exp.build(early, 'A', 'warm')
        net = model(name)('H60', seed, early[4])
        f.attach(net)
        assert sum(p.numel() for p in net.parameters()) == PARAMS[name]
        assert cfg['structure'] == name and cfg['attention_radius'] == 1371
        print(name, seed, 'warm', cfg['initial'], cfg['parameters'], len(draws),
              cfg['plan'], flush=True)
        return
    early_stages(name, seed, early)
    extension_stage(name, seed, late)
    tail_stage(name, seed, early, late)
    print('Verified', name, seed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=STRUCTURES)
    parser.add_argument('seed', type=int, choices=range(3))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    if not args.check:
        uuid = os.environ['CUDA_VISIBLE_DEVICES']
        assert (uuid.startswith('GPU-') and ',' not in uuid
                and uuid != 'GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5')
        torch.cuda.set_per_process_memory_fraction(
            min(1., 7 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    run(args.name, args.seed, args.check)
