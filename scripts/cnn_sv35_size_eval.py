"""Incrementally verify Size50 exports and cross-fit d,u on original validation only."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_eval as ev, cnn_sv35_size_train as t, cnn_sv35_size_queue as q

ROOT=t.ROOT
ARMS=('H-P6',*t.JOBS)
PAIRS=[(a,'H-P6') for a in t.JOBS]+[('H-P3','H-P0')]
MATCH=('seed','stage','train_rows','sampling_arm','period_rule','scale','sv','od_input','max_frames',
       'ln_half','sigma_ms','events','stats','precision','power','manifest','protocol','schedule',
       'steps','plan','offset','total_views','arm','end_lr','objective','jitter','phase_ms',
       'random_mirror','mirror_prob','pool_source','sources')


def paths(arm,seed):
    if arm=='H-P6':
        p=t.f.parent_folder('D',seed)
        return p.parent/'warm',p,t.f.folder('D',seed,'bt')
    folder=ROOT/arm
    return (folder/'A'/str(seed)/'warm',folder/'A'/str(seed)/'joint',folder/'bt'/str(seed))


def audit(arm,seed):
    if arm!='H-P6':
        assert q.check(arm,seed)
    parent=None
    proof=[]
    for path,ref in zip(paths(arm,seed),paths('H-P6',seed),strict=True):
        row=t.job.read(path/'result.json')
        cfg=row['config']
        assert t.job.check(path,cfg) and cfg==t.job.read(path/'config.json')
        base=t.job.read(ref/'config.json')
        for k in MATCH:
            assert cfg[k]==base[k],(path,k)
        assert cfg.get('parent')==parent
        if arm!='H-P6':
            for source,digest in cfg['size_sources'].items():
                local=Path('scripts')/source
                if source=='cnn_sv35_backbone_train.py' and t.train.digest(local)!=digest:
                    # The second host has the standalone Old90 launcher set to seed 0.
                    remote=ROOT/'source27'/source
                    assert seed==2 and t.train.digest(remote)==digest
                    assert remote.read_bytes()==local.read_bytes().replace(b'\nSEED = 1\n',b'\nSEED = 0\n')
                elif source!='cnn_sv35_size_train.py':
                    assert t.train.digest(local)==digest
        parent=row['files']['final.pt']
        proof.append(dict(files=row['files'],pairs=cfg['total_views'],params=cfg['parameters'],
                          device=row['runtime']['gpu'],seconds=row['seconds'],plan=cfg['plan']))
    model=t.make('H60',seed,dict(mean=[0.]*20,std=[1.]*20),name=arm)
    t.attach(model)
    ck=t.torch.load(path/'final.pt',map_location='cpu',weights_only=True)
    assert ck['config']==cfg and sum(p.numel() for p in model.parameters())==cfg['parameters']
    model.load_state_dict(ck['model'])
    assert t.job.rf.old.state_digest(model)==row['state']
    return proof


def evaluate(mode,done,frames):
    ds=ev.p4.evaluation('val',dan=mode=='dan')
    assert len(ds.y)==(117450 if mode=='full' else 40296)
    family=ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds=list(ev.link.cv.make_folds(ds,family,'family'))
    sources={Path(p).name:t.train.digest(p) for p in (__file__,ev.__file__,ev.link.__file__,
             ev.link.po.__file__,ev.link.cv.__file__,ev.p4.__file__,ev.p4.SPLIT_INFO)}
    rows,full,con=[],{},[]
    losses={}
    arms={}
    for name in ARMS:
        keys=[s for s in range(3) if (name,s) in done]
        paths1=[paths(name,s)[-1]/'val_scores.csv' for s in keys]
        raw=[ev.read_scores(p,ds,frames) for p in paths1]
        if not keys:
            continue
        ids=[t.train.digest(p) for p in paths1]
        inputs=[(s,v,[h]) for s,v,h in zip(keys,raw,ids,strict=True)]
        if len(keys)==3:
            inputs.append(('ensemble',np.mean(raw,axis=0),ids))
        for seed,vals,digests in inputs:
            file=ROOT/'calibration'/f'{mode}.{name}.{seed}.json'
            result,_=ev.cached_fit(ds,folds,vals,file,sources,digests)
            fields={'nll':result['floor'],'acc':result['acc']}
            losses[name,seed]=fields
            record={k:float(np.average(v,weights=ds.weight)) for k,v in fields.items()}
            if seed=='ensemble':
                full[name]=record
                if name=='H-P6':
                    old=t.job.read(ev.ROOT/'validation.ensemble.json')[mode]['groups']['all']['metrics']
                    np.testing.assert_allclose([record['nll'],record['acc']],[old['D.bt.floor'],old['D.bt.acc']],rtol=0,atol=1e-9)
            else:
                arms[name,seed]=record
            rows.append(dict(mode=mode,arm=name,seed=seed,**record))
        if len(keys)==3:
            rows.append(dict(mode=mode,arm=name,seed='mean',**{
                k:np.mean([arms[name,s][k] for s in keys]) for k in ('nll','acc')}))
    contrasts=[(a,b) for a,b in PAIRS if a in full and b in full]
    masks={'all':np.ones(len(ds.y),bool)}
    if mode=='full':
        dur=ev.length.duration_masks(ds,[frames[i] for i in ds.ids])
        masks.update({k:dur[k] for k in ev.length.CELLS})
    for metric in ('nll','acc'):
        vals={name:losses[name,'ensemble'][metric] for name in full}
        if not contrasts:
            continue
        ci=ev.length.account_intervals(ds.account,ds.weight,vals,contrasts,2000)
        leave=ev.length.leave_family(family[ds.ia],family[ds.ib],ds.weight,vals,contrasts)
        for a,b in contrasts:
            key=a+'-'+b
            delta=vals[a]-vals[b]
            item=dict(mode=mode,arm=a,reference=b,metric=metric,
                      delta=float(np.average(delta,weights=ds.weight)),
                      low=ci[key][0],high=ci[key][1],**leave[key])
            for seed in range(3):
                item[f'seed{seed}']=arms[a,seed][metric]-arms[b,seed][metric]
            for group,mask in masks.items():
                if mask.any():
                    item[group]=float(np.average(delta[mask],weights=ds.weight[mask]))
            con.append(item)
    return rows,con


def run():
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    done={(name,s):audit(name,s) for name in ARMS for s in range(3)
          if (paths(name,s)[-1]/'result.json').exists()}
    assert len(done)>=3
    frames=ev.p4.ChartCache().frames
    ev.KINDS=('floor',)
    rows,con=[],[]
    for mode in ('full','dan'):
        metrics,pairs=evaluate(mode,done,frames)
        rows+=metrics
        con+=pairs
    for file,values in [('scores',rows),('contrasts',con)]:
        if values:
            t.train.save_file(ROOT/(file+'.csv'),lambda p:pd.DataFrame(values).to_csv(p,index=False))
    t.train.dump(ROOT/'validation.json',dict(split='val',complete=len(done)==len(ARMS)*3,
                 audit={f'{k}/{s}':v for (k,s),v in done.items()},scores=rows,contrasts=con))
    print('verified',len(done),'of 15 with H-P6 controls',flush=True)
    print(pd.DataFrame(rows).query("seed=='ensemble'").to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
