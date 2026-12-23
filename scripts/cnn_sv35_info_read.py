"""E5. Fit each normalized representation independently. No final d/u skip."""
import numpy as np
import torch
from torch.nn import functional as F

from dcr.cnn_history import square_threshold
from scripts import cnn_sv35_info as info, cnn_sv35_khead_train as k

STEPS = 96


def layout(counts, mass):
    """Compact rectangular batches of similar lengths for Newton pooling."""
    order = counts.argsort()
    offsets = np.r_[0, counts.cumsum()]
    groups = []
    start = 0
    while start < len(counts):
        stop = np.searchsorted(counts[order], max(counts[order[start]]*2,256), side='right')
        ix = order[start:stop]
        t = np.arange(counts[ix].max())[None, :]
        valid = t < counts[ix,None]
        pos = torch.tensor(np.where(valid, offsets[ix,None]+t,0),device=mass.device)
        p = mass[pos] * torch.as_tensor(valid,device=mass.device)
        groups.append((pos,p))
        start = stop
    return groups, torch.tensor(order.argsort(),device=mass.device)


def scores(r, groups, back, reference=False):
    pred = []
    for pos, p in groups:
        v = r[pos]
        pred.append(square_threshold(v,p,delta=.16)[0] if reference else k.pool(v[:,None,:],p)[:,0])
    return torch.cat(pred)[back]


def fit(folder, seed, digest):
    obj = torch.load(folder/'frozen.pt',map_location='cpu',weights_only=True,mmap=True)
    assert obj['sha'] == digest and obj['source'] == info.old.train.digest(info.__file__)
    n = obj['n']
    ids = obj['ids'].numpy()
    assert set(ids[:n]) == set(info.old.p4.chart_table().query("split=='train'").index)
    assert set(ids[n:]) == set(info.old.p4.chart_table().query("split=='val'").index)
    a,b,y,w = k.comparisons(seed,ids[:n])
    od = obj['od'].cuda()
    counts = obj['counts'].numpy()
    limit = counts[:n].sum()
    mass = obj['p'].cuda()
    assert mass.min()>0
    # No validation forwards during fitting.
    train = layout(counts[:n],mass[:limit])
    valid = layout(counts[n:],mass[limit:])
    out = dict(ids=ids[n:],base=obj['base'][n:].numpy())
    report = dict(n_train=n,n_val=len(ids)-n,pairs=len(y),steps=STEPS,heads={},
                  method='d-only zero-init weighted sigmoid BT + 1e-4*L2/2, fitted OD, no u',
                  pool=info.old.train.digest(k.__file__))

    def loss(pred):
        return w @ F.binary_cross_entropy_with_logits(pred[b]-pred[a],y,reduction='none')

    for key in info.READS:
        h = obj[key][:limit].to(device='cuda',dtype=torch.float32)
        std, mu = torch.std_mean(h,dim=0)
        std.clamp_min_(1e-5)
        h.sub_(mu).div_(std)
        # Fit all endpoints simultaneously, with identical optimizer and zero initialization.
        theta = torch.zeros(97, device=h.device, requires_grad=True)
        opt = torch.optim.LBFGS([theta],max_iter=STEPS, max_eval=2*STEPS,
                                tolerance_change=1e-10,line_search_fn='strong_wolfe')
        history=[]
        def closure():
            opt.zero_grad(set_to_none=True)
            d = scores(h@theta[:96],*train)+theta[96]*od[:n]
            v = loss(d)
            objv = v+.00005*theta.square().sum()
            objv.backward()
            history.append(float(v.detach()))
            return objv
        opt.step(closure)
        closure()
        with torch.no_grad():
            stats = dict(train_nll=history[-1],history=history,
                         iterations=opt.state[theta]['n_iter'],grad=float(theta.grad.norm()))
            del h
            val = obj[key][limit:].to(device='cuda',dtype=torch.float32)
            r = val.sub_(mu).div_(std) @ theta[:96]
            pred = scores(r,*valid,reference=True)
            stats['newton_max_err'] = float((pred-scores(r,*valid)).abs().max())
            assert stats['newton_max_err']<1e-4
            assert torch.isfinite(pred).all() and history[-1] < history[0]
            out[key] = (pred+theta[96]*od[n:]).cpu().numpy()
            for name,v in [('head',theta),('mu',mu),('std',std)]:
                out[key+'_'+name] = v.cpu().numpy()
            report['heads'][key]=stats
            print('fit',key,history[-1],stats['iterations'],stats['grad'],flush=True)
            del val
    return report,out
