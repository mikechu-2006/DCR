"""Exploratory aggregate timing checks on local author-authorised data only."""
import os,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_mechanism_local import TAB,OUT,keys,build,t,raster,p4
from scripts.cnn_sv35_mechanism_summary import summarize
from scripts.cnn_sv35_density27 import density

def normal(z):
    r=rankdata(z,axis=0)
    r-=r.mean(axis=0)
    return r/np.maximum(1e-12,np.linalg.norm(r,axis=0))

def chart_scores(k,od_beta,scale):
    row=TAB.loc[k]
    ev=raster._events(p4.history.OSU_DIR/f'{k}.osu',row.checksum,row.notes)
    time,lane,_=ev.T
    ix=raster._nearest(time)
    g=np.log1p(density(np.bincount(ix),.5)[ix])
    with np.load(OUT/'scores'/f'{k}.npz') as f:
        r=f['r'].astype(float)
        q=f['d']-od_beta*((row.od-scale['mean'])/scale['std'])
    above=np.maximum(r-q[:,None],0)
    signals=np.stack([g,r.mean(0),above.mean(0),(above**2).mean(0),(above>0).mean(0)])
    return time,lane,r,signals

def stats(data,sec,lags):
    time,lane,r,signals=data
    starts=np.arange(time[0],time[-1]-sec*1000+1,sec*1000)
    # Positive lag compares the outcome in [a,b) with demands in [a-lag,b-lag).
    bounds=starts[None,:]-np.array(lags)[:,None]
    a=np.searchsorted(time,bounds)
    b=np.searchsorted(time,bounds+sec*1000)
    count=b-a
    # Accumulate each window independently so equal windows stay tied.
    feats={'nps':count}
    for name,signal in zip(('gauss','mean','excess','square','active'),signals):
        values=[]
        for i,lag in enumerate(lags):
            bins=(time-time[0]+lag)//int(sec*1000)
            mask=(bins>=0)&(bins<len(starts))
            def totals(x):
                return np.bincount(bins[mask],weights=x[mask],minlength=len(starts))/np.maximum(count[i],1)
            v=np.mean([totals(x) for x in r],axis=0) if name=='mean' else totals(signal)
            values.append(v)
        feats[name]=np.stack(values)
    valid=((bounds>=time[0])&(bounds+sec*1000<=time[-1])&(count>0)).all(0)
    i0=lags.index(0)
    left,right=a[i0],b[i0]
    # Re-pool on note starts only, matching the timing target (no release observations).
    bins=(time-time[0])//int(sec*1000)
    L=len(starts)
    hard=np.zeros((3,L))
    top=np.zeros((3,L))
    for j,(l,h) in enumerate(zip(left,right)):
        if h==l:continue
        part=np.sort(r[:,l:h],axis=1)[:,::-1]
        z=(h-l)*.1
        top[:,j]=part@np.clip(z-np.arange(h-l),0,1)/z
        hard[:,j]=part[:,0]
    low=np.full_like(hard,r.min()-.4)
    high=hard.copy()
    for _ in range(27):
        mid=(low+high)*.5
        for i in range(3):
            x=np.maximum(0,r[i,:right[-1]]-mid[i,bins[:right[-1]]])
            test=np.bincount(bins[:right[-1]],weights=x*x,minlength=L)>.16*count[i0]
            low[i,test]=mid[i,test]
            high[i,~test]=mid[i,~test]
    fixed={'peak':hard.mean(0),'top':top.mean(0),'root':((low+high)/2).mean(0)}
    return left,right,feats,fixed,valid

def design(k,data,trials,sec,lags,matched):
    time,lane,r,signals=data
    l,h,features,fixed,valid=stats(data,sec,lags)
    count=h-l
    def total(x):
        cum=np.r_[0.,np.cumsum(x,dtype=float)]
        return cum[h]-cum[l]
    zero=lags.index(0)
    for err in trials:
        ok=np.isfinite(err)
        med=np.array([np.median(err[(lane==i)&ok]) if np.any((lane==i)&ok) else 0. for i in range(4)])
        abs_err=np.abs(err.astype(float)-med[lane])
        hits=total(ok)
        mask=(count>=sec*4)&(hits>=sec*3)
        if matched:mask&=valid
        if mask.sum()<max(8,24//sec):continue
        mae=total(np.where(ok,abs_err,0))/np.maximum(hits,1)
        targets=normal(mae[mask])
        vectors={f'{name}_{lag}':x[mask] for name,series in features.items()
                 for lag,x in zip(lags,series)}
        vectors.update({name:x[mask] for name,x in fixed.items()})
        vectors['position']=np.flatnonzero(mask)
        X=normal(np.column_stack(list(vectors.values())))
        yield k,list(vectors),X,targets

def readouts(rows,sec,lags,player):
    labels=rows[0][1]
    names={k:i for i,k in enumerate(labels)}
    B=['position','nps_0','gauss_0']
    H=['mean_0','excess_0','square_0','active_0','peak','top','root']
    sets={'density_fit':B,'h_fit':H,'both':B+H}
    if len(lags)>1:
        past=[x for x in lags if x>0]
        bp=[f'{a}_{d}' for d in past for a in ('nps','gauss')]
        hp=[f'{a}_{d}' for d in past for a in ('mean','square')]
        future=[f'{a}_{-d}' for d in past for a in ('nps','gauss','mean','square')]
        sets.update(density_lag=B+bp,density_future=B+[f'{a}_{-d}' for d in past for a in ('nps','gauss')],h_lag=H+hp,both_lag=B+H+bp+hp,
                    both_future=B+H+future,both_density_history=B+H+bp,
                    both_previous=B+H+[f'{a}_{int(sec*1000)}' for a in ('nps','gauss','mean','square')],
                    both_next=B+H+[f'{a}_{-int(sec*1000)}' for a in ('nps','gauss','mean','square')])
    # Average products over plays per chart before fitting. Each chart has one vote.
    ids=np.array([x[0] for x in rows])
    groups=TAB.loc[ids].beatmapset_id.values
    all_g=np.unique(groups)
    shuffled=np.random.default_rng(20261227).permutation(all_g)
    lookup={g:i%5 for i,g in enumerate(shuffled)}
    fold=np.array([lookup[g] for g in groups])
    weights=1/pd.Series(ids).map(pd.Series(ids).value_counts()).values
    result=[{} for _ in rows]
    for name,cols in sets.items():
        columns=[names[x] for x in cols]
        xx=[row[2][:,columns] for row in rows]
        yy=[row[-1] for row in rows]
        for f in range(5):
            seen=np.flatnonzero(fold!=f)
            test=np.flatnonzero(fold==f)
            assert not set(groups[seen])&set(groups[test])
            mat=sum(weights[j]*(xx[j].T@xx[j]) for j in seen)
            vec=sum(weights[j]*(xx[j].T@yy[j]) for j in seen)
            theta=np.linalg.solve(mat+.1*weights[seen].sum()*np.eye(len(columns)),vec)
            for j in test:
                pred=xx[j]@theta
                result[j][name]=float(normal(pred)@yy[j])
    for j,(_,_,x,y) in enumerate(rows):
        d=result[j]
        for col,v in zip(labels,x.T@y):d[col]=v
        for a,b in [('both','density_fit'),('h_fit','density_fit'),('h_fit','mean_0'),
                     ('root','mean_0'),('square_0','mean_0'),('top','mean_0'),
                     ('gauss_0','mean_0'),('h_lag','h_fit'),('both_lag','both'),
                     ('both_lag','density_lag'),('both_lag','both_future'),('density_lag','density_future'),
                     ('both_lag','both_density_history'),('both_previous','both_next'),
                     ('both_previous','both'),('both_next','both'),
                     ('top','gauss_0'),('root','gauss_0'),('square_0','gauss_0'),
                     ('both','h_fit')]:
            if a in d:d[a+'-'+b]=d[a]-d[b]
        for lag in lags:
            if lag<=0:continue
            for col in ('mean','square','gauss'):
                key=f'{col}_{lag}'
                d[key+'-zero']=d[key]-d[col+'_0']
                d[key+'-mirror']=d[key]-d[f'{col}_{-lag}']
        if sec==.25:
            # Same controls in both directions. Use linear residuals of ranks per play.
            ctrls=B+H+['nps_250','gauss_250','nps_-250','gauss_-250']
            Z=x[:,[names[key] for key in ctrls]]
            scores=np.column_stack((y,x[:,names['square_250']],x[:,names['square_-250']]))
            e=scores-Z@np.linalg.lstsq(Z,scores,rcond=None)[0]
            norm=np.linalg.norm(e,axis=0)
            if (norm>1e-9).all():
                u,v,w=(e/norm).T
                d['prev_partial']=u@v
                d['next_partial']=u@w
                d['partial_diff']=u@(v-w)
    df=pd.DataFrame(result,index=ids).groupby(level=0).mean()
    out=summarize(df)
    out.update(plays=len(rows),windows=sum(len(x[-1]) for x in rows))
    if sec==4 and len(lags)==1:
        old=json.loads((OUT/f'{player}.json').read_text())['4']
        for a,b in [('mean_0','h'),('gauss_0','gauss'),('nps_0','nps')]:
            assert abs(out[a][0]-old[b][0])<1e-6,(a,out[a],old[b])
    return out

def main():
    scale=t.job.read(t.f.exp.base.moments.STATS)['scaler']
    beta=np.array([build('H60',i)[0].od_slope.item() for i in range(3)])
    for player in ('A','B'):
        out={}
        with np.load(OUT/player/'timing_110.npz') as trials:
            pool={k:(chart_scores(k,beta,scale),trials[str(k)]) for k in sorted(keys(player))
                  if TAB.loc[k,'split']!='train'}
        for sec,lags in [(4,[0]),(4,[-4000,-2000,-1000,-500,-250,0,250,500,1000,2000,4000]),
                         (1,[-2000,-1000,-500,-250,0,250,500,1000,2000]),
                         (.25,[-500,-250,0,250,500])]:
            rows=[row for k,(data,err) in pool.items() for row in design(k,data,err,sec,lags,len(lags)>1)]
            key='fixed' if len(lags)==1 else f'lag{sec}'
            res=readouts(rows,sec,lags,player)
            out[key]=res
            print(player,key,res['charts'],res['plays'],{n:round(res[n][0],4) for n in
                ['mean_0','root','top','square_0','gauss_0','density_fit','h_fit','both','h_lag','both_lag'] if n in res},flush=True)
        (OUT/f'{player}_readout.json').write_text(json.dumps(out,indent=2,allow_nan=False))

if __name__=='__main__':
    os.umask(0o077)
    main()
