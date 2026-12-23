"""Local validation-only calibration and frozen-probe checks for E1-E5."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_info as info, cnn_sv35_info_grad as grad
from scripts import cnn_sv35_factor_eval as ev

ROOT, ARCHS = info.ROOT, tuple(info.WEIGHTS)
HEADS = (*info.READS, 'base')
SEEDS = (0,1,2)


def intervals(ds, family, delta):
    # Conditional on the trained seeds and the calibrated validation predictions.
    g = np.unique(ds.account,return_inverse=True)[1]
    denom = np.bincount(g,weights=ds.weight)
    numer = np.bincount(g,weights=ds.weight*delta)
    rng = np.random.default_rng(20261222)
    means = []
    for _ in range(20):
        resample = rng.integers(len(denom),size=(100,len(denom)))
        means.extend(numer[resample].sum(1)/denom[resample].sum(1))
    a,b = np.split(np.unique(np.r_[family[ds.ia],family[ds.ib]],return_inverse=True)[1],2)
    def leave(v):
        return v.sum()-np.bincount(a,v,minlength=1+max(a.max(),b.max()))-np.bincount(b,v*(a!=b),minlength=1+max(a.max(),b.max()))
    dif = leave(ds.weight*delta)/leave(ds.weight)
    return dict(delta=float(numer.sum()/denom.sum()),ci=np.percentile(means,[2.5,97.5]).tolist(),
                leave_family=[float(dif.min()),float(dif.max())])


def calibrated(ds,folds,d):
    x,t = ev.link.po.oriented(d,np.zeros_like(d),ds.ia,ds.ib,ds.y)
    ll = np.full(len(x),np.nan)
    params={}
    for name,ca,test in folds:
        par = ev.link.calibrate(x[ca],t[ca],ds.weight[ca],'floor')
        params[name] = par
        assert np.isnan(ll[test]).all()
        ll[test]=ev.link.losses(x[test],t[test],par)
    assert np.isfinite(ll).all()
    acc = (.5+.5*np.sign(d[ds.ib]-d[ds.ia]) == ds.y).astype(float)
    return ll,acc,params


def evaluate():
    all_rows, contrasts, fits = [], {}, {}
    for mode in ('full','dan'):
        ds = ev.p4.evaluation('val',dan=mode=='dan')
        assert len(ds.y)==(117450 if mode=='full' else 40296)
        family=ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        folds=list(ev.link.cv.make_folds(ds,family,'family'))
        for arch in ARCHS:
            preds = []
            for seed in SEEDS:
                folder = ROOT/arch/str(seed)
                record = json.loads((folder/'read.json').read_text())
                assert record['sha']==info.WEIGHTS[arch][seed]
                orig = (info.old.ROOT if arch=='H60' else info.bb.ROOT/arch)/'Old90'/str(seed)
                df = pd.read_csv(orig/'val_scores.csv').set_index('beatmap_id')
                with np.load(folder/'read.npz') as z:
                    np.testing.assert_allclose(df.loc[z['ids'],'score'],z['base'],atol=2e-6,rtol=0)
                    idx=pd.Index(z['ids']).get_indexer(ds.ids)
                    assert min(idx)>=0
                    preds.append(np.array([z[k][idx] for k in HEADS],dtype=float))
            for seed,pred in [*enumerate(preds),('ensemble',np.mean(preds,axis=0))]:
                losses={}
                for key,d in zip(HEADS,pred,strict=True):
                    ll,acc,parameters = calibrated(ds,folds,d)
                    fits[f'{mode}/{arch}/{seed}/{key}']=parameters
                    row=dict(mode=mode,arch=arch,seed=seed,layer=key,
                             nll=np.average(ll,weights=ds.weight),acc=np.average(acc,weights=ds.weight))
                    losses[key]=ll,acc
                    all_rows.append(row)
                    if seed=='ensemble':
                        print(row,flush=True)
                if seed=='ensemble':
                    for a,b in [('hA','h6'),('h9','hA'),('h12','h9'),('h12','hA'),('h12','base')]:
                        for j,label in enumerate(('nll','acc')):
                            contrasts[f'{mode}/{arch}/{a}-{b}/{label}']=intervals(ds,family,losses[a][j]-losses[b][j])
    pd.DataFrame(all_rows).to_csv(ROOT/'readouts.csv',index=False)
    (ROOT/'calibrations.json').write_text(json.dumps(fits,indent=2))
    (ROOT/'contrasts.json').write_text(json.dumps(contrasts,indent=2))


def diagnostics():
    sens, pca, dec, train = [], [], [], []
    centers, probes, sample = [], [], []
    for arch in ARCHS:
        for s in SEEDS:
            f=ROOT/arch/str(s)
            for stage in ['grad','repr','read']:
                row=json.loads((f/(stage+'.json')).read_text())
                assert row['sha']==info.WEIGHTS[arch][s]
                assert row['runner']==info.old.train.digest(info.__file__)
                name='scripts/cnn_sv35_info_'+stage+'.py'
                assert row['source']==info.old.train.digest(name)
                data=dict(arch=arch,seed=s)
                if stage=='read':
                    for k,v in row['heads'].items():
                        train.append(dict(**data,layer=k,**{a:b for a,b in v.items() if a!='history'}))
                if stage=='repr':
                    assert row['decoder']==info.old.train.digest('scripts/cnn_sv35_info_decode.py')
                    for layer,tar in row['decode']['probes'].items():
                        for key,val in tar.items():
                            dec.append(dict(**data,layer=layer,target=key,**val))
                    for layer,pc in row['pca'].items():
                        for dim,info1 in pc['compression'].items():
                            pca.append(dict(**data,layer=layer,k=int(dim),retained=pc['retained'][dim],
                                            **{'n'+k:v for k,v in pc['dims'].items()},**info1))
                    with np.load(f/'repr.npz') as z:
                        sample.append(np.r_[z['train_ids'],z['val_ids'],z['ids']])
                if stage=='grad':
                    with np.load(f/'grad.npz') as z:
                        centers.append(np.stack((z['ids'],z['tokens'])))
                        np.testing.assert_array_equal(z['lag_ms'],grad.LAG)
                        probes.append({k:z[k] for k in grad.RADII})
                        for k in grad.RADII:
                            np.testing.assert_allclose(z[k+'_rows'].sum(1),1,atol=1e-6)
                            assert z[k][abs(grad.LAG)>grad.RADII[k]*10].sum()==0
            assert set(np.load(f/'read.npz')['ids'])==set(ev.p4.chart_table().query("split=='val'").index)
        for k in grad.RADII:
            for seed,avg in [*enumerate(v[k] for v in probes[-3:]),('mean',np.mean([v[k] for v in probes[-3:]],0))]:
                d=grad._describe(avg)
                bands=d.pop('bands')
                sens.append(dict(arch=arch,seed=seed,layer=k,**d,**bands))
    for group in [centers,sample]:
        for ar in group[1:]:
            np.testing.assert_array_equal(ar,group[0])
    for name,rows in [('sensitivity',sens),('decode',dec),('pca',pca),('fit',train)]:
        pd.DataFrame(rows).to_csv(ROOT/(name+'.csv'),index=False)
    curves={'lag_ms':grad.LAG}
    for j,arch in enumerate(ARCHS):
        for k in grad.RADII:
            curves[arch+'_'+k]=np.mean([v[k] for v in probes[3*j:3*j+3]],0)
    pd.DataFrame(curves).to_csv(ROOT/'curves.csv',index=False)
    print('Checked',centers[0].shape[1],'paired onset centers and',len(train),'trained probes.')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        diagnostics()
        evaluate()
