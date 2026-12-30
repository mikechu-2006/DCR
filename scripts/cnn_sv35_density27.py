"""Gaussian onset density controls. Fit only train-C, report only on original validation."""
from pathlib import Path
import sys,os,json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.signal import fftconvolve
from scipy.optimize import minimize

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_p4_period_c as clean, cnn_sv35_raster as raster
from scripts import cnn_sv35_factor_eval as ev
from scripts.master_table_fixed180 import pairs
from scripts.cnn_sv35_length import account_intervals
OUT=p4.RUN_DIR/'mechanism27'
SCALES=(.125,.5,2.)
NAMES=['global','g125','g500','g2000']

def density(onsets, sigma):
    radius=round(4*sigma*100)
    kernel=np.exp(-.5*(np.arange(-radius,radius+1)/(100*sigma))**2)
    return fftconvolve(onsets,kernel*(100/kernel.sum()),mode='same').clip(0)

def pool(r,p):
    lo,hi=r.min()-.4,r.max()
    for _ in range(32):
        mid=(lo+hi)/2
        if p@np.maximum(0,r-mid)**2 > .16*p.sum():lo=mid
        else:hi=mid
    return (lo+hi)/2

def features(row,raw=False):
    import hashlib
    data=(p4.history.OSU_DIR/f'{row.Index}.osu').read_bytes()
    assert hashlib.md5(data,usedforsecurity=False).hexdigest()==row.checksum
    events=[]
    for line in data.split(b'[HitObjects]')[-1].splitlines():
        parts=line.strip().split(b',',5)
        if len(parts)==6 and parts[0].isdigit():
            kind=int(parts[3])
            events.append((int(parts[2]),int(parts[5].split(b':')[0]) if kind&128 else -1))
    assert len(events)==row.notes
    starts,ends=np.array(events).T
    hold=ends>=0
    starts=raster._nearest(starts)
    ends=np.maximum(raster._nearest(ends[hold]),starts[hold]+1)
    n=max(starts.max(),ends.max(initial=0))+1
    onset=np.bincount(starts,minlength=n)
    pos=np.r_[starts,ends]//2
    weights=np.r_[np.where(hold,.5,1.),np.full(len(ends),.5)]
    mass=np.bincount(pos,weights=weights)
    idx=np.flatnonzero(mass)
    if raw:
        return pool(density(onset,.5)[idx*2],mass[idx])
    vals=[np.log1p(100*row.notes/n)]
    for sigma in SCALES:
        local=np.log1p(density(onset,sigma)[idx*2])
        vals.append(pool(local,mass[idx]))
    return vals+[row.od]

def fit(train,fts):
    sub=fts.loc[sorted(train.beatmap_id.unique())]
    data=pairs(train,{k:i for i,k in enumerate(sub.index)})
    a,b,y=data['ia'],data['ib'],data['y']
    assert len(y)==4272793
    w=2/(data['pn']-1)
    w/=w.sum()
    for name,cols in [('g500+od',['g500','od']),('multi+od',NAMES+['od'])]:
        x=fts[cols].to_numpy()/sub[cols].std().values
        z=sub[cols].to_numpy()/sub[cols].std().values
        def objective(coef):
            d=z@coef
            logit=d[b]-d[a]
            res=w*(expit(logit)-y)
            g=np.bincount(b,res,len(z))-np.bincount(a,res,len(z))
            return w@(np.logaddexp(0,logit)-y*logit),g@z
        res=minimize(objective,np.zeros(len(cols)),jac=True,method='BFGS',options={'gtol':1e-7})
        assert res.success or np.linalg.norm(res.jac)<1e-5
        print('fit',name,res.x,res.fun)
        fts[name]=x@res.x

def evaluate(fts):
    v=p4.evaluation('val')
    ids=list(v.ids)
    folds=list(ev.link.cv.make_folds(v,p4.chart_table().loc[ids].beatmapset_id.to_numpy(),'family'))
    h=np.mean([pd.read_csv(p4.RUN_DIR/f'gap_order/S24/to90/{s}/val_scores.csv').set_index('beatmap_id').loc[ids,['score','u']].values for s in range(3)],axis=0)
    scores={'H60':h.T,'H60-d':(h[:,0],np.zeros(len(ids)))}
    # Literal notes/s sensitivity check without log compression, validation only.
    raw=np.array([features(row,raw=True) for row in p4.chart_table().loc[ids].itertuples()])
    scores['raw500']=(raw,np.zeros(len(ids)))
    for name in NAMES+['g500+od','multi+od']:
        scores[name]=(fts.loc[ids,name].values,np.zeros(len(ids)))
    ev.KINDS=('floor',)
    hits={}; nll={}; out={}
    for name,(d,u) in scores.items():
        loss,_=ev.crossfit(v,folds,d,u)
        hits[name]=loss['acc']
        nll[name]=loss['floor']
        out[name]=dict(acc=np.average(hits[name],weights=v.weight),nll=np.average(nll[name],weights=v.weight))
        print(name,out[name])
    assert round(out['H60']['nll'],6)==.486315
    for key,values in [('acc',hits),('nll',nll)]:
        out[key+'_ci']=account_intervals(v.account,v.weight,values,[('H60',k) for k in values if k!='H60'],2000)
    (OUT/'density.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'features.csv'
    if not path.exists():
        table=p4.chart_table().query("split!='test'")
        rows=[]
        for i,row in enumerate(table.itertuples()):
            rows.append(features(row))
            if i%500==0:print(i)
        fts=pd.DataFrame(rows,index=table.index,columns=NAMES+['od'])
        fts.to_csv(path)
    fts=pd.read_csv(path,index_col=0)
    fit(clean.load_records('train'),fts)
    evaluate(fts)
