"""Cache Old90 train/val onset tokens and exact inner products of full (time x 96) inputs."""
import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_train as old

ROOT = old.p4.RUN_DIR / 'khead'
MODELS = ('b254d903cf98672fa210c32cd2c2ebe8e42224e4c53eb392f66a61a0831cf555',
          '9c251843c082afc50dc2f7029af9ffaf303063855883d10a0c92514f37218dd2',
          '0c22a85298d983bbf903cb13b8d159fbb6d101b10add1c4860a3f38827abcfbb')


def gram(trajectories, device, chunk=48):
    # Sum the full time-aligned dot products in slabs, including silent positions.
    # Sort to avoid allocating the common trailing zero tail of short charts.
    order = np.argsort([-len(v) for v in trajectories])
    lengths = np.array([len(trajectories[i]) for i in order])
    n = len(order)
    z = torch.zeros(n, n, device=device, dtype=torch.float64)
    for lo in range(0, int(lengths[0]), chunk):
        m = int((lengths > lo).sum())
        data = [trajectories[i][lo:lo+chunk] for i in order[:m]]
        x = torch.nn.utils.rnn.pad_sequence(data, batch_first=True).flatten(1).to(device).float()
        z[:m, :m].add_(x @ x.T)
        del x
    back = torch.as_tensor(order.argsort(), device=device)
    return z[back][:,back].float().cpu()


@torch.no_grad()
def cache(seed):
    folder = ROOT / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder/'features.pt'
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    src = old.ROOT/'Old90'/str(seed)/'final.pt'
    assert old.train.digest(src) == MODELS[seed]
    state = torch.load(src,map_location='cpu',weights_only=True)
    cfg = state['config']
    assert cfg['protocol'] == old.p4.PROTOCOL and cfg['seed'] == seed and cfg['target']==90
    stats = old.job.read(old.exp.base.moments.STATS)
    assert cfg['stats']==old.train.digest(old.exp.base.moments.STATS)
    net = old.exp.base.NoSV('H60',seed,stats)
    old.exp.attach(net,'B')
    old.exp.attach(net,'U')
    net.load_state_dict(state['model'])
    net.cuda().eval().requires_grad_(False)
    charts = old.p4.chart_table().sort_index()
    od = ((charts.od-stats['scaler']['mean'])/stats['scaler']['std']).astype(np.float32).to_dict()
    inputs = old.job.rf.old.Inputs(old.exp.Notes(),od)
    captured = []
    hook = net.local.head.register_forward_hook(lambda mod, args, val: captured.append((args[0],val)))
    ids, full, allh, mass, raw, counts, base = [], [], [], [], [], [], []
    lengths = []
    for split in ('train','val'):
        which = list(charts.index[charts.split==split])
        for g in old.train.groups(which,inputs.frames,old.job.rf.MAX_FRAMES):
            b = inputs.batch(g)
            p = b[2]
            pred = old.joint.du.features(net,SimpleNamespace(batch=lambda _: b),g,old.job.DEVICE)
            h, r = captured.pop()
            h = h.to('cpu',dtype=torch.bfloat16)
            assert h.shape[:2]==p.shape and h.shape[2]==96
            r = r.squeeze(-1).float().cpu()
            mask = p>0
            allh.append(h[mask])
            mass.append(p[mask].float())
            raw.append(r[mask])
            counts.extend(mask.sum(1).tolist())
            base.append(pred[:,:2].cpu())
            ids.extend(g)
            for idx,bid in enumerate(g):
                m = (inputs.frames[bid]+1)//2
                full.append(h[idx,:m])
                lengths.append(m)
            if len(ids)%1000<len(g):
                print('Encoded',len(ids),round(time.monotonic()-start,1),flush=True)
        if split=='train':
            n_train=len(ids)
    hook.remove()
    assert len(ids)==12814 and n_train==10761 and len(set(ids))==len(ids)
    print('Full Gram',len(ids),max(lengths),sum(counts),flush=True)
    # Accumulate shorter FP32 products into FP64. Long TF32 dot products missed the tolerance.
    torch.backends.cuda.matmul.allow_tf32=False
    z = gram(full, 'cuda')
    for k in (0, n_train-1, n_train, len(ids)-1):
        for j in (0, n_train-1, n_train, len(ids)-1):
            m = min(lengths[k],lengths[j])
            ref = (full[k][:m].double()*full[j][:m]).sum()
            torch.testing.assert_close(z[k,j].double(),ref,rtol=1e-4,atol=.1)
    result = dict(seed=seed, sha=MODELS[seed], source=old.train.digest(__file__), n_train=n_train,
                  ids=torch.tensor(ids), base=torch.cat(base), counts=torch.tensor(counts),
                  h=torch.cat(allh), p=torch.cat(mass), r=torch.cat(raw), gram=z,
                  lengths=torch.tensor(lengths), link=net.link.cpu(), seconds=time.monotonic()-start)
    assert result['h'].shape==(sum(counts),96) and min(counts)>0
    old.train.save_file(dest,lambda f:torch.save(result,f))
    print('Cached',seed,round(time.monotonic()-start,1),'seconds',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(3))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(.64)
    cache(parser.parse_args().seed)
