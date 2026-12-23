"""Frozen Old90 readout diagnostic, no test or validation targets used."""
import argparse
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_khead_cache import ROOT, MODELS, old
from scripts import cnn_sv35_khead_cache as cache

TAU = .4
STEPS = 64
ARMS = ['linear','mlp4','mlp32','pre4','post2','post4','post8','mean64','flat64','flat_direct64']


def pool(r, p):
    """Differentiable square threshold on [batch, k, time], with shared onset mass."""
    with torch.no_grad():
        v = r.detach()
        p = p[:,None,:]
        mass = p.sum(-1)
        # Jensen lower bound, then Newton steps on RMS positive excess.
        d = (p*v).sum(-1)/mass-TAU
        for _ in range(10):
            a = (v-d.unsqueeze(-1)).relu()
            w = p*a
            q = ((w*a).sum(-1)/mass).sqrt()
            d = d+(q-TAU)*q*mass/w.sum(-1).clamp_min(1e-10)
        w = p*(v-d.unsqueeze(-1)).relu()
        w = w/w.sum(-1,keepdim=True)
    if r.requires_grad:
        d = d+((r-r.detach())*w).sum(-1)
    return d


def merge(x):
    return TAU*(torch.logsumexp(x/TAU,dim=1)-math.log(x.shape[1]))


class TokenHead(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name.startswith('mlp'):
            k = int(name[3:])
            self.head = nn.Sequential(nn.Linear(96,k),nn.GELU(),nn.Linear(k,1,bias=False))
            nn.init.zeros_(self.head[-1].weight)
        else:
            k = 1 if name=='linear' else int(name[-1])
            self.head = nn.Linear(96,k,bias=False)
            with torch.no_grad():
                self.head.weight.normal_(0,.10/math.sqrt(96))
                self.head.weight.sub_(self.head.weight.mean(0))

    def forward(self, h, r, p, individual=False):
        v = r[:,None,:] + self.head(h).transpose(1,2).contiguous()
        if self.name.startswith('pre'):
            v = merge(v)[:,None,:]
        roots = pool(v,p)
        if individual:
            return roots
        return roots[:,0] if roots.shape[1] == 1 else merge(roots)


def projection(gram, n):
    """Coordinates of the full flattened inputs in the span of training inputs.

    Compute X Q for an orthonormal basis Q of rows of X_train by eigendecomposition.
    No validation rows enter the basis, centering or scale.
    """
    g = gram.double()
    g = (g+g.T)/2
    g = g/g[:n,:n].diagonal().mean()
    vals,vecs = torch.linalg.eigh(g[:n,:n].contiguous())
    # Duplicate trajectories may be identical even when chart ids differ.
    use = vals>1e-7
    print('Basis rank',int(use.sum()),'min eigenvalue',float(vals.min()),flush=True)
    feat = g[:,:n]@(vecs[:,use]/vals[use].sqrt())
    err = (feat@feat[:n].T-g[:,:n]).abs().max().item()
    assert err<5e-6, err
    feat = feat-feat[:n].mean(0)
    return (feat/feat[:n].square().mean().sqrt()).float(),err


def comparisons(seed,ids):
    meta = old.job.read(old.MANIFEST)
    idx = {bid:k for k,bid in enumerate(ids)}
    data = []
    for part,ref in [(str(seed),meta['plans'][str(seed)]),
                     ('Old90'+str(seed),meta['suffix'][str(seed)]['arms']['Old90'])]:
        path = old.PLAN/(part+'.npz')
        assert old.train.digest(path)==ref['sha256']
        with np.load(path,allow_pickle=False) as z:
            pos = np.array([idx[b] for b in z['ids']])
            offset = np.repeat(z['ci'][:-1],np.diff(z['pi']))
            a,b = (pos[offset+z[k]] for k in ('a','b'))
            data.append((a,b,z['y'],z['w']))
    a,b,y,w = [torch.from_numpy(np.concatenate(t)).cuda() for t in zip(*data)]
    assert (w>0).all() and (a!=b).all() and len(y)>890000
    return a.long(),b.long(),y.float(),w.float()/w.sum()


def buckets(obj):
    count = obj['counts'].numpy()
    off = np.r_[0,count.cumsum()]
    n = obj['n_train']
    order = np.argsort(count)
    back = torch.tensor(order.argsort(),device='cuda')
    assert len(count)==len(obj['base']) and off[-1]==len(obj['h'])
    print('Tokens',off[-1],count.max(),flush=True)
    # Per-coordinate scaling of frozen h is fitted on train onsets only.
    mean = obj['h'][:off[n]].float().mean(0)
    std = obj['h'][:off[n]].float().std(0).clamp_min_(1e-5)
    batches=[]
    head=0
    while head<len(count):
        size = count[order[head]]
        end = min(len(count),head+max(1,int(900000/(size*1.35))),
                  np.searchsorted(count[order],size*1.35,side='right'))
        ix=order[head:end]
        t = np.arange(count[ix].max())[None,:]
        valid = t<count[ix,None]
        j = np.where(valid,off[ix,None]+t,0)
        h = ((obj['h'][j].cuda().float()-mean.cuda())/std.cuda()).bfloat16()
        p = (obj['p'][j]*torch.from_numpy(valid)).cuda()
        r = obj['r'][j].cuda()
        batches.append((h,r,p))
        head=end
    return batches,back


def run(seed):
    start=time.monotonic()
    folder=ROOT/str(seed)
    data=torch.load(folder/'features.pt',map_location='cpu',weights_only=True)
    assert data['sha']==MODELS[seed] and data['source']==old.train.digest(cache.__file__)
    n=data['n_train']
    ids=data['ids'].numpy()
    base,u=data['base'].cuda().T
    a,b,y,w=comparisons(seed,ids[:n])
    scale=(.5*((2*u[a]).exp()+(2*u[b]).exp())).rsqrt()
    link=data['link'].cuda()
    def loss(d):
        z,_=old.exp.link_logits((d[b]-d[a])*scale,'B',link)
        return w@F.binary_cross_entropy_with_logits(z,y,reduction='none')
    base_loss=float(loss(base))
    flat,err=projection(data['gram'].cuda(),n)
    del data['gram']
    batches,back=buckets(data)
    del data['h']
    root=torch.cat([pool(r[:,None,:],p)[:,0] for h,r,p in batches])[back]
    shift=base-root
    avg=torch.cat([((p/p.sum(1,keepdim=True))[:,None,:]@h.float()).squeeze(1) for h,r,p in batches])[back]
    avg=(avg-avg[:n].mean(0))/avg[:n].std(0).clamp_min(1e-5)
    print('Verified',seed,'train loss',base_loss,'n',len(y),'batches',len(batches),'gram error',err,flush=True)
    scores=dict(ids=ids[n:],base=base[n:].cpu().numpy())
    report=dict(seed=seed,model=MODELS[seed],source=old.train.digest(__file__),cache_source=data['source'],
                train_pairs=len(y),train_charts=n,flatten_dim=int(data['lengths'].max())*96,
                train_nll=base_loss,gram_error=err,rank=flat.size(1),arms={})
    for name in ARMS:
        torch.manual_seed(7710+seed)
        global_head=name.startswith(('mean','flat'))
        direct=name=='flat_direct64'
        if global_head:
            inputs=avg if name=='mean64' else flat
            net=nn.Sequential(nn.Linear(inputs.shape[1],64),nn.GELU(),nn.Linear(64,1,bias=False))
            if not direct:
                nn.init.zeros_(net[-1].weight)
            lr=.003 if name=='mean64' else (.0006 if direct else .00015)
        else:
            net=TokenHead(name)
            lr=.004 if name.startswith('mlp') else .0015
        net.cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
        row=report['arms'][name]=dict(parameters=sum(p.numel() for p in net.parameters()),lr=lr,trace={})
        def forward():
            if global_head:
                return (shift if direct else base)+net(inputs).squeeze(-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return shift+torch.cat([net(h,r,p) for h,r,p in batches])[back]
        t=time.monotonic()
        for step in range(STEPS+1):
            opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(step<STEPS):
                pred=forward()
                nll=loss(pred)
                # Uniform scalar-output control for every readout, including the direct MLP.
                penalty=.005*(pred[:n]-base[:n]).square().mean() if not direct else 0.
            if step in (0,16,32,STEPS):
                row['trace'][str(step)]=dict(nll=nll.item(),rms=(pred[:n]-base[:n]).square().mean().sqrt().item())
                if step==0 and name in ('mlp4','mlp32','mean64','flat64','linear'):
                    torch.testing.assert_close(base,pred,rtol=0,atol=2e-6)
            if step<STEPS:
                (nll+penalty).backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.param_groups[0]['lr']=lr*(.5+.5*math.cos(math.pi*step/STEPS))
                opt.step()
        assert torch.isfinite(pred).all()
        if name.startswith('post'):
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                components=torch.cat([net(h,r,p,True) for h,r,p in batches])[back][n:]
                centered=components-components.mean(0)
                row['dispersion']=centered.std(1).square().mean().sqrt().item()
                row['pair_corr']=torch.corrcoef(components.T).triu(1).sum().item()/math.comb(components.shape[1],2)
        row['seconds']=time.monotonic()-t
        row['peak_gib']=torch.cuda.max_memory_allocated()/2**30
        print(name,row,flush=True)
        scores[name]=pred[n:].cpu().numpy()
        old.train.save_file(folder/(name+'.pt'),lambda path:torch.save(net.state_dict(),path))
    report['seconds']=time.monotonic()-start
    def save(tmp):
        with tmp.open('wb') as fp:
            np.savez_compressed(fp,**scores)
    old.train.save_file(folder/'scores.npz',save)
    report['scores']=old.train.digest(folder/'scores.npz')
    old.train.dump(folder/'report.json',report)
    print('Complete',seed,report['seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(3))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(.70)
    run(parser.parse_args().seed)
