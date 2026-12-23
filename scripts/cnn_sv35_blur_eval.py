"""A995 validation scan. Test only 0, 20 ms and the locked Old90 full-validation optima."""
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_noise90_eval as prior
from scripts.cnn_sv35_blur_export import SIGMA_MS

e, cv = prior.e, prior.cv
ev = e.ev
ROOT = e.p4.RUN_DIR/'blur'


def scores(ds, arm, column):
    split = ds.split
    ref = prior.read_scores(ds, (.4,.6)[column], False)[arm]
    with np.load(ROOT/'ln_ratio.npz') as f:
        ln = f['ratio'][np.searchsorted(f['ids'], ds.ids)]
        np.testing.assert_array_equal(f['ids'][np.searchsorted(f['ids'], ds.ids)], ds.ids)
    with np.load(ROOT/f'both_{split}.npz') as f:
        np.testing.assert_array_equal(f['sigma'],SIGMA_MS)
        np.testing.assert_array_equal(f['ids'], ds.ids)
        both = f['both'][:,int(arm=='C'),:,:,column]
    head = []
    for s in range(3):
        with np.load(ROOT/f'seed{s}.npz') as f, np.load(ROOT/f'raw{s}.npz') as raw:
            model = e.folder('Old90',s) if arm=='B' else prior.run.ROOT/'C'/str(s)
            assert str(f[arm+'_sha']) == str(raw[arm+'_sha']) == e.sha(model/'final.pt')
            np.testing.assert_array_equal(f['sigma'],SIGMA_MS)
            np.testing.assert_array_equal(f[split+'_ids'],ds.ids)
            z=f[arm+'_'+split][:,:,column].astype(float)
            np.testing.assert_array_equal(z[:,0],ref[str(s)][0])
            np.testing.assert_allclose(both[s,ln==0],z[ln==0],atol=6e-6,rtol=0)
            head.append(z)
    u = np.array([ref[str(s)][1] for s in range(3)])
    return ln, {name+str(ms):np.stack([d[:,:,j],u],axis=1)
                for name,d in [('H',np.stack(head)),('T',both)] for j,ms in enumerate(SIGMA_MS)}


def fit(x,y,w):
    beta = ev.ha.du.fit_slope(x,y,w)
    return dict(beta=float(beta),**ev.saturated(beta*x,y,w,ev.ha.PENALTY))


def predict(x,y,params):
    a,c = params['a'],params['c']
    z = ev.ha.link.saturate(x*params['beta'],a,a/ev.ha.CAP+c)
    return np.logaddexp(0.,z)-y*z


def metrics(ds, pred, folds, params):
    x = ev.oriented(ds,pred)
    if folds is not None:
        loss = np.full(len(x), np.nan)
        for _,t,h in folds:
            if len(h):
                loss[h] = predict(x[h],ds.y[h],fit(x[t],ds.y[t],ds.weight[t]))
        params = fit(x,ds.y,ds.weight)
    else:
        loss = predict(x,ds.y,params)
    assert np.isfinite(loss).all()
    return loss, ((1+np.sign(x))/2==ds.y).astype(float), params


def run(split, arm, dan, locked=None):
    mode = 'dan06' if dan else 'full04'
    ds=e.p4.evaluation(split,dan=dan)
    prior_data=e.read(prior.OUT/('val_fit.json' if split=='val' else 'heldout.json'))['modes'][mode]
    family=e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds=cv.family_folds(ds,family) if split=='val' else None
    ln, variants=scores(ds,arm,int(dan))
    data, params, values = {},{},{}
    for name,arr in variants.items():
        if locked is not None and name not in locked['params']:
            continue
        out=metrics(ds,arr.mean(0),folds,None if locked is None else locked['params'][name])
        values[name],values[name+'acc'],params[name]=out
        data[name]=[float(np.average(x,weights=ds.weight)) for x in out[:2]]
        if name=='H0':
            np.testing.assert_allclose(data[name], [prior_data['ensemble']['all']['metrics'][arm+'_'+k]
                                                  for k in ('sat','acc')],atol=1e-10,rtol=0)
        print(split,arm,mode,name,*[round(v,7) for v in data[name]],flush=True)
    if locked is None:
        if arm=='B' and not dan:
            winners={a:min((k for k in data if k.startswith(a)),key=lambda k:data[k][0]) for a in 'HT'}
            ev.write(ROOT/'selection.json', dict(winners=winners,grid=list(SIGMA_MS)))
        winners=e.read(ROOT/'selection.json')['winners']
        keep={0,20,*(int(n[1:]) for n in winners.values())}
        params={k:v for k,v in params.items() if int(k[1:]) in keep}
    pairs=[(k,'H0') for k in params if k!='H0']
    pairs.extend((k,'T0') for k in params if k.startswith('T') and k!='T0')
    pairs.extend((k,'H'+k[1:]) for k in params if k.startswith('T') and k!='T0')
    pairs += [(a+'acc',b+'acc') for a,b in pairs]
    use={k:values[k] for k in set(t for pair in pairs for t in pair)}
    masks={'all':np.ones(len(ds.y),bool)}
    mx=np.maximum(ln[ds.ia],ln[ds.ib])
    if dan:
        masks['near']=e.target.near_threshold(ds)
    else:
        masks.update(any_ln=mx>0,high_ln=mx>=.5)
    groups={k:ev.paired(ds,family,m,use,pairs,2000) for k,m in masks.items()}
    return dict(scores=data,params=params,groups=groups)


if __name__=='__main__':
    os.umask(0o077)
    for split in ['val','test']:
        result={}
        for arm in ['B','C']:
            for dan in [False,True]:
                key=arm+('_dan' if dan else '_full')
                locked=e.read(ROOT/'val.json')[key] if split=='test' else None
                result[key]=run(split,arm,dan,locked)
                ev.write(ROOT/(split+'.json'),result)
