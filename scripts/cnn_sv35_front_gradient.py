"""Paired input Jacobians of frozen Front50 models at the original E1 anchors."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_rf_attention import _rotate
from scripts import cnn_sv35_front_eval as f, cnn_sv35_info_grad as e1

ROOT = f.ROOT / 'diagnostics'
PARENT = f.ROOT.parent / 'info_phase1'
ARMS = ('S8','P0','D8','D16','S16')


def load(name, seed, audit):
    folder = f.paths('H-'+name,seed)[-1]
    assert f.ev.train.digest(folder/'final.pt') == audit[f'H-{name}/{seed}'][-1]['files']['final.pt']
    net=f.run.make('H60',seed,{'mean':[0.]*20,'std':[1.]*20},name=name)
    f.size.attach(net)
    net.load_state_dict(torch.load(folder/'final.pt',map_location='cpu',weights_only=True)['model'])
    return net.eval().requires_grad_(False)


def measure(net,x,positions,probes,output):
    # Only real frames, even crop offset. Compute a single attention query with
    # the original absolute RoPE positions and the complete key/value window.
    x=x.detach().requires_grad_()
    l=net.local
    h=F.pad(x[:,:12],(0,0,0,3))
    for layer in (l.conv1,l.conv2,l.conv3):
        h=F.gelu(layer(h))
    h=l.norm(h.transpose(1,2).contiguous())
    valid=torch.ones_like(h[:,:,:1],dtype=torch.bool)
    for block in l.blocks:
        h=block(h,valid)
    t=x.shape[-1]//4
    if output:
        a=net.attention
        assert not a.use_raw and a.radius==1371
        w=h[:,t-a.radius:t+a.radius+1]
        q,k,v=a.qkv(a.norm1(w)).view(len(h),len(w[0]),3,4,24).unbind(2)
        angle=(positions[:,None]+torch.arange(-a.radius,a.radius+1))[...,None,None]*a.freq
        c,s=angle.cos(),angle.sin()
        q=_rotate(q,c,s)[:,a.radius:a.radius+1]
        k=_rotate(k,c,s)
        z=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
        y=h[:,t]+a.out(z.reshape(len(x),96))
        val=l.head(y+a.ffn(y)).flatten()
        scores=[val.sum()]
    else:
        scores=[(h[:,t]*p).sum() for p in probes]
    g=torch.zeros_like(x[:,0])
    for i,score in enumerate(scores):
        dx,=torch.autograd.grad(score,x,retain_graph=i+1<len(scores))
        g+=dx[:,:12].abs().sum(1)
    radius=6+2*sum(net.dilations)+2*net.radius*int(output)
    assert not g[:,(torch.arange(g.size(1))-2*t).abs()>radius].any()
    assert g.isfinite().all() and (g.sum(1)>0).all()
    return (g/g.sum(1,keepdim=True)).numpy(), val.detach() if output else h[:,t].detach()


def main():
    ROOT.mkdir(exist_ok=True)
    audit=f.ev.job.read(f.ROOT/'validation.json')['audit']
    cache=f.ev.p4.ChartCache()
    anchor=np.load(PARENT/'H60/0/grad.npz')
    ids=anchor['ids'].tolist()
    ts=torch.tensor(anchor['tokens'])
    assert len(set(ids))==96 and set(f.ev.p4.chart_table().loc[ids].split)=={'val'}
    xs=[]
    for bid,t in zip(ids,ts.tolist()):
        x,_,p,n=cache.batch([bid])
        assert e1._choose(p[0].numpy(),int(n[0]),bid)==t
        xs.append(x[0,:12,t*2-3000:t*2+3002].clone())
    x=torch.stack(xs)
    probes=torch.tensor(np.stack([np.random.default_rng([e1.SEED,i,1]).standard_normal((4,96))
                                  for i in ids],axis=1),dtype=torch.float32)
    rows=[]
    for output in (False,True):
        stage='r' if output else 'pre'
        xx=x if output else x[:,:,2840:3162]
        lag=np.arange(-xx.size(-1)//2+1,xx.size(-1)//2+1)*10
        span=np.abs(lag)
        for arm in ARMS:
            all_curves=[]
            for seed in range(3):
                net=load(arm,seed,audit)
                parts=[]
                for start in range(0,len(ids),4 if output else 32):
                    sl=slice(start,start+(4 if output else 32))
                    m,_=measure(net,xx[sl],ts[sl],probes[:,sl],output)
                    parts.append(m)
                all_curves.append(np.concatenate(parts))
            data=np.stack(all_curves).astype('float64')
            np.savez_compressed(ROOT/f'{arm}_{stage}.npz',lag=lag,ids=ids,tokens=ts.numpy(),mass=data)
            for seed,m in enumerate([*data,data.mean(0)]):
                curve=m.mean(0)
                cdf=np.cumsum(np.bincount(span//10,weights=curve))
                rows.append(dict(stage=stage,arm=arm,seed=seed if seed<3 else 'mean',
                    **{f'q{q}':10*np.searchsorted(cdf,q/100) for q in (50,90,95,99)},
                    near160=curve[(span>=140)&(span<=180)].sum(),
                    **{f'gt{k}':curve[span>k].sum() for k in (80,160,220,320,380,480,640,800,1000,1320,8000)}))
            pd.DataFrame(rows).to_csv(ROOT/'gradient.csv',index=False)
            print(stage,arm,rows[-1],flush=True)


if __name__=='__main__':
    main()
