"""Frozen feature probes with matched scalar residual readouts, train and val only."""
import os
import math
import time
import argparse
from pathlib import Path
import sys
import gc

import torch
import torch.nn.functional as F
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_khead_train as k

old=k.old


@torch.no_grad()
def extract(data):
    seed=data['seed']
    folder=old.ROOT/'Old90'/str(seed)
    path=folder/'final.pt'
    assert old.train.digest(path)==data['sha']==k.MODELS[seed]
    state=torch.load(path,map_location='cpu',weights_only=True)
    stats=old.job.read(old.exp.base.moments.STATS)
    assert state['config']['stats']==old.train.digest(old.exp.base.moments.STATS)
    net=old.exp.base.NoSV('H60',seed,stats)
    old.exp.attach(net,'B')
    old.exp.attach(net,'U')
    net.load_state_dict(state['model'])
    net.cuda().eval().requires_grad_(False)
    charts=old.p4.chart_table().sort_index()
    od=((charts.od-stats['scaler']['mean'])/stats['scaler']['std']).astype(np.float32).to_dict()
    inputs=old.job.rf.old.Inputs(old.exp.Notes(),od)
    stages={'stem':net.local.norm,'block6':net.local.blocks[5],'attention':net.attention,
            'last':net.local.blocks[-1]}
    collected={}
    def hook(key):
        def record(mod,args,value):
            collected[key]=value
        return record
    hooks=[layer.register_forward_hook(hook(key)) for key,layer in stages.items()]
    dest={name:torch.empty_like(data['h']) for name in ('stem','block6','attention','prev','next')}
    dest['last']=data['h']
    cursor=offset=0
    for part in ('train','val'):
        ids=list(charts.index[charts.split==part])
        for group in old.train.groups(ids,inputs.frames,old.job.rf.MAX_FRAMES):
            end=cursor+len(group)
            assert data['ids'][cursor:end].tolist()==group
            x,od,p,lengths=inputs.batch(group)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                score=net(x.cuda(),od,p.cuda(),lengths.cuda())
            torch.testing.assert_close(score.cpu(),data['base'][cursor:end,0],rtol=0,atol=1e-6)
            a,t=torch.nonzero(p.cuda()>0,as_tuple=True)
            ix=slice(offset,offset+len(a))
            h=collected['last']
            assert torch.equal(h[a,t].cpu(),dest['last'][ix])
            for key in ('stem','block6','attention'):
                dest[key][ix]=collected[key][a,t].cpu()
            for key,dt in [('prev',-1),('next',1)]:
                j=t+dt
                live=(j>=0)&(2*j<lengths.cuda()[a])
                dest[key][ix]=(h[a,j.clamp(0,h.size(1)-1)]*live[:,None]).cpu()
            cursor,offset=end,ix.stop
            collected.clear()
            if cursor%3000<len(group):
                print('Verified activations',cursor,flush=True)
    assert cursor==len(data['ids']) and offset==len(data['h'])
    for handle in hooks:
        handle.remove()
    return dest


def fit(data,keys,features,loss):
    n=data['n_train']
    base=data['base'][:,0].cuda()
    data['h']=features[keys[0]] if len(keys)==1 else torch.cat([features[key] for key in keys],1)
    batches,back=k.buckets(data)
    del data['h']
    baseline=torch.cat([k.pool(r[:,None,:],p)[:,0] for h,r,p in batches])[back]
    shift=base-baseline
    net=torch.nn.Linear(96*len(keys),1,bias=False).cuda()
    torch.nn.init.zeros_(net.weight)
    lr=.0015
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
    trace={}
    for step in range(k.STEPS+1):
        opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step<k.STEPS):
            parts=[]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                for h,r,p in batches:
                    v=r+net(h).squeeze(-1)/math.sqrt(len(keys))
                    parts.append(k.pool(v[:,None,:],p)[:,0])
            pred=shift+torch.cat(parts)[back]
            nll=loss(pred)
            penalty=.005*(pred[:n]-base[:n]).square().mean()
        if step in (0,16,32,k.STEPS):
            trace[str(step)]=dict(nll=nll.item(),rms=(pred[:n]-base[:n]).square().mean().sqrt().item())
        if step<k.STEPS:
            (nll+penalty).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.param_groups[0]['lr']=lr*(.5+.5*math.cos(math.pi*step/k.STEPS))
            opt.step()
    assert torch.isfinite(pred).all()
    return pred[n:].cpu().numpy(),dict(trace=trace,inputs=keys,parameters=96*len(keys)),net.state_dict()


def main(seed):
    start=time.monotonic()
    folder=k.ROOT/str(seed)
    data=torch.load(folder/'features.pt',map_location='cpu',weights_only=True)
    del data['gram']
    features=extract(data)
    n=data['n_train']
    idx=data['ids'].numpy()
    a,b,y,w=k.comparisons(seed,idx[:n])
    base,u=data['base'].cuda().T
    scale=(.5*((2*u[a]).exp()+(2*u[b]).exp())).rsqrt()
    link=data['link'].cuda()
    def loss(d):
        z,_=old.exp.link_logits((d[b]-d[a])*scale,'B',link)
        return w@F.binary_cross_entropy_with_logits(z,y,reduction='none')
    report=dict(seed=seed,sha=data['sha'],source=old.train.digest(__file__),
                trainer=old.train.digest(k.__file__),arms={})
    scores=dict(ids=idx[n:])
    designs={'stem':['stem'],'block6':['block6'],'attention':['attention'],
             'neighbor':['prev','last','next'],'crosslayer':['stem','block6','last']}
    for name,keys in designs.items():
        gc.collect()
        torch.cuda.empty_cache()
        v,result,state=fit(data,keys,features,loss)
        scores[name]=v
        report['arms'][name]=result
        old.train.save_file(folder/(name+'.pt'),lambda p:torch.save(state,p))
        print(name,result,flush=True)
    def save(tmp):
        with tmp.open('wb') as fp:
            np.savez_compressed(fp,**scores)
    old.train.save_file(folder/'layers.npz',save)
    report.update(seconds=time.monotonic()-start,scores=old.train.digest(folder/'layers.npz'))
    old.train.dump(folder/'layers.json',report)
    print('Complete',seed,report['seconds'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(3))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(.70)
    main(parser.parse_args().seed)
