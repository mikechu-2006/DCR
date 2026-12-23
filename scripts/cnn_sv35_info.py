"""E1-E5 paired frozen Old90 probes. No test features or scores."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_backbone_train as bb

old = bb.old
exp = bb.exp
ROOT = old.p4.RUN_DIR / 'info_phase1'
READS = ('h6', 'hA', 'h9', 'h12')
LAYERS = ('h0', 'h2', 'h4', *READS)
DEV = torch.device('cuda')


WEIGHTS = {
    "H60": [
        "b254d903cf98672fa210c32cd2c2ebe8e42224e4c53eb392f66a61a0831cf555",
        "9c251843c082afc50dc2f7029af9ffaf303063855883d10a0c92514f37218dd2",
        "0c22a85298d983bbf903cb13b8d159fbb6d101b10add1c4860a3f38827abcfbb"
    ],
    "A2-160": [
        "c953b75ca07f157d49d5e406656091836e6dc608b4bf397ee1bf1efc22a92463",
        "1f2ad4702063e2cc95cd6d54738331766d76c2724d74e296c8277785d23724cb",
        "b256877f715d0285885a2a509aad67d619fe81df3330443d245ec3c8002372d0"
    ]
}


def load(arch, seed, device=DEV):
    folder = (old.ROOT if arch == 'H60' else bb.ROOT / arch) / 'Old90' / str(seed)
    digest = old.train.digest(folder / 'final.pt')
    saved = torch.load(folder / 'final.pt', map_location='cpu', weights_only=True)
    cfg = saved['config']
    assert digest == WEIGHTS[arch][seed]
    assert cfg['seed'] == seed and cfg['budget_arm'] == 'Old90' and cfg['arm'] == 'H60'
    assert cfg.get('backbone', 'H60') == arch and cfg['protocol'] == old.p4.PROTOCOL
    assert cfg['stats'] == old.train.digest(exp.base.moments.STATS)
    stats = old.job.read(exp.base.moments.STATS)
    assert stats['cache_sha256'] == old.train.digest(old.p4.history.CACHE_DIR / 'index.json')
    net = bb.NoSV('H60', seed, stats) if arch == 'H60' else bb.model('H60', seed, stats, arch=arch)
    exp.attach(net, 'B')
    exp.attach(net, 'U')
    net.load_state_dict(saved['model'])
    net.to(device).eval().requires_grad_(False)
    charts = old.p4.chart_table().sort_index()
    od = ((charts.od-stats['scaler']['mean']) / stats['scaler']['std']).astype(np.float32).to_dict()
    inputs = old.job.rf.old.Inputs(exp.Notes(), od)
    ids = {k: charts.index[charts.split == k].tolist() for k in ['train', 'val']}
    return net, inputs, ids, digest


def selected(ids, inputs, split, n):
    pool = [i for i in ids[split] if inputs.frames[i] >= 7500]
    return np.random.default_rng(221226).permutation(pool)[:n].tolist()


def layers(net):
    return {'conv1': net.local.conv1, 'conv2': net.local.conv2,
            'h0': net.local.norm, 'hA': net.attention, **{
                f'h{i}': net.local.blocks[i-1] for i in (2, 3, 4, 6, 9, 12)}}


def collect(net, keys, store):
    def capture(key):
        def hook(mod, args, val):
            store[key] = val
        return hook
    return [layers(net)[key].register_forward_hook(capture(key)) for key in keys]


def forward(net, batch):
    x, od, p, n = batch
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return net(x.cuda(), od, p.cuda(), n.cuda(), return_details=True)


@torch.no_grad()
def cache(net, inputs, ids, digest, folder):
    dest = folder / 'frozen.pt'
    if dest.exists():
        raise FileExistsError(dest)
    t0 = time.monotonic()
    h = {}
    handles = collect(net, READS, h)
    tokens = {key: [] for key in READS}
    counts, pid, mass, base = [], [], [], []
    for split in ('train', 'val'):
        for g in old.train.groups(ids[split], inputs.frames, old.job.rf.MAX_FRAMES):
            batch = inputs.batch(g)
            score, _ = forward(net, batch)
            p = batch[2]
            sel = p > 0
            at = torch.nonzero(sel, as_tuple=False).cuda()
            for key in READS:
                tokens[key].append(h[key][at[:, 0], at[:, 1]].bfloat16().cpu())
            mass.append(p[sel])
            counts.extend(sel.sum(1).tolist())
            pid.extend(g)
            base.append(score.float().cpu())
            h.clear()
            if len(pid) % 2000 < len(g):
                print('encoded', len(pid), round(time.monotonic()-t0, 2), flush=True)
    for handle in handles:
        handle.remove()
    n = len(ids['train'])
    assert n == 10761 and len(pid) == len(set(pid)) == 12814 and min(counts)>0
    data = dict(sha=digest, n=n, ids=torch.tensor(pid), counts=torch.tensor(counts),
                od=torch.tensor([inputs.od[i] for i in pid]), p=torch.cat(mass),
                base=torch.cat(base), source=old.train.digest(__file__))
    for key in READS:
        data[key] = torch.cat(tokens.pop(key))
        assert data[key].shape == (sum(counts),96)
    old.train.save_file(dest, lambda tmp: torch.save(data,tmp))
    print('cached', len(pid),sum(counts),round(time.monotonic()-t0, 2), flush=True)


def run(stage, arch, seed):
    folder = ROOT / arch / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    net, inputs, ids, digest = load(arch,seed)
    np.random.seed(20261222)
    torch.manual_seed(20261222)
    print('start', stage, arch, seed, digest, flush=True)
    start = time.monotonic()
    if stage == 'cache':
        cache(net, inputs, ids, digest, folder)
        return
    if stage == 'read':
        from scripts import cnn_sv35_info_read as module
        report, outputs = module.fit(folder, seed, digest)
    elif stage == 'grad':
        from scripts import cnn_sv35_info_grad as module
        report, outputs = module.measure(net, inputs, selected(ids, inputs, 'val', 96), DEV)
    else:
        from scripts import cnn_sv35_info_repr as module
        report, outputs = module.run(net,inputs,ids)
    report.update(arch=arch, seed=seed, sha=digest, source=old.train.digest(module.__file__),
                  runner=old.train.digest(__file__), seconds=time.monotonic()-start)
    np.savez_compressed(folder / (stage+'.npz'), **outputs)
    (folder / (stage+'.json')).write_text(json.dumps(report,allow_nan=False,indent=2))
    print('done', stage, arch, seed, round(report['seconds'],2),flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    a = argparse.ArgumentParser()
    a.add_argument('seed',type=int,choices=range(3))
    a.add_argument('stages',nargs='+',choices=['cache','grad','repr','read'])
    opt = a.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1., 14*2**30/torch.cuda.get_device_properties(0).total_memory))
    for stage in opt.stages:
        for model in ('H60','A2-160'):
            run(stage,model,opt.seed)
            torch.cuda.empty_cache()
