"""E3 task probes and E4 one-layer-at-a-time PCA interventions."""
from pathlib import Path

import numpy as np
import torch

from dcr.cnn_sv35_raster import RasterCache
from scripts import cnn_sv35_info as info, cnn_sv35_info_decode as decoder


def pca(x):
    x = x.astype(np.float64)
    mean = x.mean(0)
    x -= mean
    e, basis = np.linalg.eigh(x.T @ x)
    fraction = e[::-1].clip(min=0).cumsum() / e.sum()
    dims = {str(level): int(np.searchsorted(fraction, level/100)+1) for level in (90,95,99)}
    return mean.astype('f'), basis[:, ::-1].astype('f'), fraction, dims


def intervention(net, key, mu, basis, k):
    # Conv1/2 are measured after GELU, at the input to the next convolution.
    pre = key.startswith('conv')
    module = (net.local.conv2 if key == 'conv1' else net.local.conv3) if pre else info.layers(net)[key]
    mean = torch.as_tensor(mu, device=info.DEV)
    q = torch.as_tensor(basis[:, :k].copy(), device=info.DEV)
    matrix = q @ q.T

    def project(h):
        with torch.autocast('cuda', enabled=False):
            return ((h.float()-mean) @ matrix + mean).to(h.dtype)

    def before(_, args):
        x = args[0].transpose(1, 2)
        return (project(x).masked_fill(~valid['frames'],0).transpose(1,2).contiguous(),)

    def after(_, args, out):
        return project(out).masked_fill(~valid['tokens'],0)

    valid = {}
    handle = module.register_forward_pre_hook(before) if pre else module.register_forward_hook(after)
    return handle, valid


@torch.no_grad()
def run(net, inputs, ids):
    assert info.old.train.digest(Path('events.npz')) == info.exp.aug.eq.EVENTS
    archive = RasterCache(archive=Path('events.npz'))
    keys = ('conv1', 'conv2', 'h0', 'h3', 'h6', 'hA', 'h9', 'h12')
    rows = {key: [] for key in keys}
    features = {}
    hooks = info.collect(net, sorted(set(keys+info.LAYERS)-{'conv1','conv2'}), features)
    for name, m in [('conv1',net.local.conv2), ('conv2',net.local.conv3)]:
        def save(mod, args, k=name):
            features[k] = args[0].transpose(1,2)
        hooks.append(m.register_forward_pre_hook(save))
    outputs, sets = {}, []
    for split, count in (('train',1024),('val',512)):
        subset = info.selected(ids, inputs, split, count)
        outputs[split+'_ids'] = np.asarray(subset)
        decode = {k: [] for k in info.LAYERS}
        labels = {}
        for g in info.old.train.groups(subset,inputs.frames,180000):
            batch = inputs.batch(g)
            info.forward(net,batch)
            it, jt, uniform = [], [], []
            for a,i in enumerate(g):
                n = int(batch[-1][a])
                assert n == archive.frames[i]
                t, y = decoder.targets(archive.events(i),batch[2][a].numpy(),n,i)
                it.extend([a]*len(t))
                jt.extend(t)
                for k,v in y.items():
                    labels.setdefault(k,[]).append(v)
                uniform.append(np.random.default_rng(i).integers(n, size=128))
            i, t = torch.tensor(it,dtype=torch.long,device=info.DEV),torch.tensor(jt,dtype=torch.long,device=info.DEV)
            for k in decode:
                decode[k].append(features[k][i,t].float().cpu().numpy())
            if split == 'train':
                i = torch.arange(len(g),device=info.DEV)[:,None]
                t = torch.tensor(np.array(uniform),device=info.DEV)
                for k in keys:
                    v = features[k][i,t if k.startswith('conv') else t//2]
                    rows[k].append(v.flatten(0,1).float().cpu().numpy())
            features.clear()
        sample = {k:np.concatenate(v) for k,v in decode.items()}
        sample['labels'] = {k:np.concatenate(v) for k,v in labels.items()}
        sets.append(sample)
    for hook in hooks:
        hook.remove()
    report = dict(decode=decoder.decode(*sets),pca={},decoder=info.old.train.digest(decoder.__file__))
    del sets
    print('decoded', report['decode']['n_train'],report['decode']['n_val'],flush=True)
    # Independent sample of validation charts for PCA. Keep short charts as well.
    subset = np.random.default_rng(20261222).permutation(ids['val'])[:192].tolist()
    batches = list(info.old.train.groups(subset, inputs.frames,180000))
    outputs['ids'] = np.array(sum(batches,[]))
    data = [inputs.batch(g) for g in batches]
    outputs['base'] = np.concatenate([info.forward(net,b)[0].cpu().numpy() for b in data])
    for key in keys:
        mu, q, frac, dims = pca(np.concatenate(rows.pop(key)))
        result = report['pca'][key] = dict(dims=dims,retained={},compression={})
        outputs['mu_'+key] = mu
        outputs['basis_'+key] = q
        outputs['variance_'+key] = frac
        for k in (16,32,48,64):
            if k > len(mu):
                continue
            hook, valid = intervention(net,key,mu,q,k)
            pred = []
            try:
                for batch in data:
                    valid['frames'] = (torch.arange(batch[0].shape[-1],device=info.DEV)[None,:,None]
                                       < batch[3].cuda()[:,None,None])
                    valid['tokens'] = valid['frames'][:,::2]
                    pred.extend(info.forward(net,batch)[0].tolist())
            finally:
                hook.remove()
            outputs[f'{key}_{k}'] = d = np.array(pred)
            base = outputs['base']
            result['retained'][k] = float(frac[k-1])
            # Remove a common additive shift, which cancels in comparisons.
            result['compression'][k] = dict(centered_rms=float((d-base).std()/base.std()),
                max_abs=float(abs(d-base).max()),corr=float(np.corrcoef(d,base)[0,1]),
                shift=float((d-base).mean()))
            if k == len(mu):
                assert result['compression'][k]['centered_rms'] < .005
        print(key, dims, flush=True)
    return report, outputs
