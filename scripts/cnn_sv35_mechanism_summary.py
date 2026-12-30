"""Local aggregate results only. Each trial is compared to itself over time."""
from pathlib import Path
from itertools import combinations
import sys,os,json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_mechanism_local import OUT, TAB, sample, keys, raster, p4
from scripts.cnn_sv35_density27 import density


def unit(x):
    n=np.linalg.norm(x)
    return x/n if n>1e-9 else np.full_like(x,np.nan)


def rank(x):
    r=rankdata(x)
    return unit(r-r.mean())


def control(n,rate,time):
    m=np.column_stack([np.ones(len(n)),rank(time),np.nan_to_num(rank(n)),np.nan_to_num(rank(rate))])
    def residual(x):
        return unit(x-m@np.linalg.lstsq(m,x,rcond=None)[0])
    return residual


def windows(key,seconds):
    row=TAB.loc[key]
    events=raster._events(p4.history.OSU_DIR/f'{key}.osu',row.checksum,row.notes)
    with np.load(OUT/'scores'/f'{key}.npz') as f:
        r,act,high,diff,d=[f[k] for k in ('r','active','top','diff','d')]
    t,lane,_=events.T
    tb=(t-t[0])//(1000*seconds)
    n=np.bincount(tb)[:-1]
    ix=raster._nearest(t)
    rate=density(np.bincount(ix),.5)[ix]
    def total(x):
        return np.bincount(tb,weights=x)[:-1]
    scores=np.stack([total(x)/np.maximum(n,1) for x in [*r,np.log1p(rate)]])
    return n,lane,total,scores,(act,high,diff,d)


def summarize(df):
    g=TAB.loc[df.index,'beatmapset_id'].to_numpy()
    codes,levels=pd.factorize(g)
    rng=np.random.default_rng(20261227)
    k=len(levels)
    draws=rng.multinomial(k,np.full(k,1/k),size=3000)
    out={'charts':len(df),'families':k}
    for label,values in df.items():
        x=values.to_numpy()
        ok=np.isfinite(x)
        if not ok.any(): continue
        num=draws@np.bincount(codes[ok],x[ok],minlength=k)
        den=draws@np.bincount(codes[ok],minlength=k)
        out[label]=[float(x[ok].mean()),*np.quantile(num[den>0]/den[den>0],[.025,.975])]
    return out


def stability(seconds):
    metrics={}
    chart_scores=[]
    errors=[]
    for key in sample():
        n,_,_,scores,(act,high,diff,d)=windows(key,seconds)
        chart_scores.append(d)
        errors.append(diff)
        keep=n>=16
        if keep.sum()<8:continue
        r0,r1,r2,gauss=scores[:,keep]
        remove=control(n[keep],gauss,np.flatnonzero(keep))
        rows=[]
        for x,y in combinations([r0,r1,r2],2):
            a,b=rank(x),rank(y)
            if not np.isfinite([a,b]).all(): continue
            size=max(1,len(x)//10)
            top=len(set(a.argsort()[-size:])&set(b.argsort()[-size:]))/size
            rows.append([a@b,remove(a)@remove(b),np.roll(a,len(a)//2)@b,top,size/len(x)])
        if rows:
            metrics[key]=[*np.mean(rows,axis=0),act.mean(),high.mean()]
    out=summarize(pd.DataFrame.from_dict(metrics,orient='index',
        columns=['rho','partial','shift','top_overlap','random_overlap','active_mass','top_grad']))
    out['chart_rho']=np.mean([rank(a)@rank(b) for a,b in combinations(np.array(chart_scores).T,2)])
    out['cpu_diff_abs_med_max']=[np.median(np.abs(errors)),np.max(np.abs(errors))]
    return out


def compare(n,lane,total,scores,err,gate):
    ok=np.isfinite(err)
    hits=total(ok)
    keep=(n>=16)&(hits>=12)
    if keep.sum()<8:return
    med=np.array([np.median(err[(lane==i)&ok]) if np.any((lane==i)&ok) else 0. for i in range(4)])
    e=np.abs(err.astype(float)-med[lane])
    mae=total(np.where(ok,e,0))[keep]/hits[keep]
    penalty=total(np.where(ok,e,gate))[keep]/n[keep]
    g=scores[3,keep]
    h=scores[:3,keep].mean(0)
    a,b,y,z=map(rank,[h,n[keep],mae,g])
    remove=control(n[keep],g,np.flatnonzero(keep))
    i,j=np.triu_indices(len(h),1)
    equal=n[keep][i]==n[keep][j]
    i,j=i[equal],j[equal]
    def acc(pred):
        return .5+.5*np.mean(np.sign(pred[i]-pred[j])*np.sign(mae[i]-mae[j])) if len(i) else np.nan
    order=h.argsort()
    k=max(1,len(order)//5)
    return dict(h=a@y,nps=b@y,gauss=z@y,delta_g=(a-z)@y,delta_nps=(a-b)@y,
        partial=remove(a)@remove(y),shift=np.roll(a,len(a)//2)@y,
        penalized=a@rank(penalty),gap_ms=mae[order[-k:]].mean()-mae[order[:k]].mean(),
        equal=acc(h),equal_g=acc(g),delta_equal=acc(h)-acc(g),pairs=len(i),windows=len(h))


def probe(player,seconds,gate):
    held=keys(player,gate)&set(TAB.index[TAB.split!='train'])
    rows=[]
    with np.load(OUT/player/f'timing_{gate}.npz') as trials:
        for key in sorted(held):
            n,lane,total,scores,_=windows(key,seconds)
            for err in trials[str(key)]:
                row=compare(n,lane,total,scores,err,gate)
                if row:rows.append(dict(key=key,**row))
    df=pd.DataFrame(rows)
    grouped=df.drop(columns=['windows','pairs']).groupby('key').mean()
    out=summarize(grouped)
    out.update(plays=len(df),windows=int(df.windows.sum()),pairs=int(df.pairs.sum()),
               equal_charts=int(grouped.equal.notna().sum()),eligible_charts=len(held))
    return out


if __name__=='__main__':
    os.umask(0o077)
    for name in sys.argv[1:] or ['A','B','stability']:
        results={}
        for seconds in [4,2,8]:
            r=stability(seconds) if name=='stability' else probe(name,seconds,110)
            print(name,seconds,{k:np.round(v,4).tolist() for k,v in r.items()})
            results[seconds]=r
        (OUT/f'{name}.json').write_text(json.dumps(results,indent=2,allow_nan=False))
