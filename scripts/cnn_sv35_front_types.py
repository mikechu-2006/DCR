"""Paired subgroup diagnostics on full validation only. No group-specific refit."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dcr.cnn_sv35_raster import RasterCache
from scripts import cnn_sv35_front_eval as f, cnn_sv35_depth_eval as old
ev=f.ev
OUT=f.ROOT/'diagnostics'
PAIRS=[(a[2:],b[2:]) for a,b in f.PAIRS]+[('A2','H60'),('S8','P6'),('P6','P0')]


def describe(ds,frames):
    source=RasterCache(archive=f.ROOT.parent/'htdt/remote/events.npz')
    rows=[]
    for bid in ds.ids:
        assert frames[bid]==source.frames[bid]
        t,l,end=source.events(bid).astype(np.int64).T
        assert (np.diff(t)>=0).all()
        n=len(t)
        counts=np.unique(t,return_counts=True)[1]
        duration=frames[bid]/100
        active=duration-t[0]/1000
        peak=(np.searchsorted(t,t+2000)-np.arange(n)).max()
        repeats=np.concatenate([np.diff(t[l==j]) for j in range(4)])
        rows.append(dict(seconds=duration,hold=(end>=0).mean(),
                         chord=counts[counts>=2].sum()/n,
                         repeat=((repeats>0)&(repeats<=160)).sum()/n,
                         density=n/active,burst=peak/min(2,active)/(n/active)))
    table=pd.DataFrame(rows)
    for k in ('chord','repeat','density','burst'):
        lo,hi=table[k].quantile([.25,.75])
        print(k,lo,hi)
        yield k+'_low',table[k].to_numpy()<=lo
        yield k+'_high',table[k].to_numpy()>=hi
    yield 'tap_only',table.hold.to_numpy()==0
    yield 'hold50',table.hold.to_numpy()>=.5
    yield 'short',table.seconds.to_numpy()<=120
    yield 'middle',(table.seconds.to_numpy()>120)&(table.seconds.to_numpy()<=240)
    yield 'long',table.seconds.to_numpy()>240
    table.describe().to_csv(OUT/'thresholds.csv')


def calibrated(ds,family,frames):
    ev.KINDS=('floor',)
    folds=list(ev.link.cv.make_folds(ds,family,'family'))
    out={}
    for arm in (*f.ARMS,'H-P6'):
        study=f.study if arm=='H-P6' else f
        report=ev.job.read(study.ROOT/'validation.json')
        files=[study.paths(arm,s)[2]/'val_scores.csv' for s in range(3)]
        cached=ev.job.read(study.ROOT/f'calibration/full.{arm}.ensemble.json')
        assert cached['key']['scores']==[ev.train.digest(p) for p in files]
        assert ev.param_hash(cached['params'])==cached['hash']
        d,u=np.mean([ev.read_scores(p,ds,frames) for p in files],axis=0)
        v=ev.crossfit(ds,folds,d,u,cached['params'])[0]
        out[arm[2:]]=(v['floor'],v['acc'])
        ref,=[r for r in report['scores'] if r['arm']==arm and r['mode']=='full' and r['seed']=='ensemble']
        np.testing.assert_allclose([np.average(x,weights=ds.weight) for x in out[arm[2:]]],
                                   [ref['nll'],ref['acc']],atol=1e-10,rtol=0)
    old_scores={}
    for code in ('H','A'):
        group=[]
        for s in range(3):
            folder=old.ARMS[code+str(s)][0]/'Old90'/str(s)
            assert ev.train.digest(folder/'val_scores.csv')==ev.job.read(folder/'result.json')['files']['val_scores.csv']
            group.append(old.e.audit.predictions(folder,ds.ids,'val'))
        old_scores[code+'ens']=np.mean(group,axis=0)
    fields,_,_=old.e.budget.validate(ds,family,old_scores)
    ref=ev.job.read(f.ROOT.parent/'depth/validation.json')['full_all']['metrics']
    for name,code in [('A2','Aens'),('H60','Hens')]:
        keys=[code+'.sat',code+'.acc']
        out[name]=tuple(fields[k] for k in keys)
        for k in keys:
            np.testing.assert_allclose(np.average(fields[k],weights=ds.weight),ref[k],atol=1e-9,rtol=0)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    ds=ev.p4.evaluation('val')
    family=ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    frames=ev.p4.ChartCache().frames
    assert len(ds.y)==117450
    groups=dict(describe(ds,frames))
    val=calibrated(ds,family,frames)
    print('Eight full-validation ensembles matched')
    masks={'all':np.ones(len(ds.y),bool)}
    for name,mask in groups.items():
        masks[name]=mask[ds.ia]&mask[ds.ib]
    for name in ('repeat_high','burst_high','chord_high'):
        masks['dense_with_'+name]=masks['density_high']&masks[name]
        masks['dense_without_'+name]=masks['density_high']&~(groups[name][ds.ia]|groups[name][ds.ib])
        masks['nondense_with_'+name]=masks[name]&~(groups['density_high'][ds.ia]|groups['density_high'][ds.ib])
    for name in ('chord','repeat','density','burst'):
        lo,hi=groups[name+'_low'],groups[name+'_high']
        masks[name+'_mixed']=(lo[ds.ia]&hi[ds.ib])|(hi[ds.ia]&lo[ds.ib])
    for name,lo,hi in [('tap_hold','tap_only','hold50'),('short_long','short','long')]:
        x,y=groups[lo],groups[hi]
        masks[name]=(x[ds.ia]&y[ds.ib])|(y[ds.ia]&x[ds.ib])
    rows,comparisons=[],[]
    for group,m in masks.items():
        if not m.any():
            continue
        weight=ds.weight[m]
        meta=dict(group=group,pairs=m.sum(),weight=weight.sum()/ds.weight.sum(),
                  accounts=len(np.unique(ds.account[m])),
                  charts=len(np.unique(np.r_[ds.ia[m],ds.ib[m]])))
        for i,metric in enumerate(('nll','acc')):
            vals={a:arr[i][m] for a,arr in val.items()}
            means={a:np.average(arr,weights=weight) for a,arr in vals.items()}
            rows.append(dict(**meta,metric=metric,**means))
            ci=ev.length.account_intervals(ds.account[m],weight,vals,PAIRS,2000)
            leave=ev.length.leave_family(family[ds.ia[m]],family[ds.ib[m]],weight,vals,PAIRS)
            for a,b in PAIRS:
                key=a+'-'+b
                comparisons.append(dict(**meta,metric=metric,arm=a,reference=b,delta=means[a]-means[b],
                                        low=ci[key][0],high=ci[key][1],**leave.get(key,{})))
    pd.DataFrame(rows).to_csv(OUT/'groups.csv',index=False)
    pd.DataFrame(comparisons).to_csv(OUT/'group_contrasts.csv',index=False)
    print(pd.DataFrame(rows).query('metric=="nll"').round(5).to_string(index=False))


if __name__=='__main__':
    main()
