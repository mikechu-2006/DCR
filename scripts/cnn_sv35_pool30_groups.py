"""Validation-only HA30 vs pooling ablations. Keep all calibration fits independent of slice."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_pool30_eval as experiment
from scripts.cnn_sv35_nocap_eval import paired


def evaluate(dan):
    ref=experiment.ref
    ds=ref.p4.evaluation('val',dan=dan)
    family=ref.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds=list(ref.make_folds(ds,family,'family'))
    prior=experiment.job.read(experiment.ROOT/'validation.json')['joint']['dan' if dan else 'full']
    masks={'all':np.ones(len(ds.y),bool)}
    if dan:
        masks['near']=experiment.target.near_threshold(ds)
    else:
        with np.load(experiment.ROOT.parent/'blur/ln_ratio.npz') as f:
            ix=np.searchsorted(f['ids'],ds.ids)
            np.testing.assert_array_equal(f['ids'][ix],ds.ids)
            ln=f['ratio'][ix]
        mx=np.maximum(ln[ds.ia],ln[ds.ib])
        masks.update(heavy=mx>=.5,other=mx<.5)
    fields={}
    for arm in ('HA','A','B','C','D'):
        scores=np.stack([experiment.verified(arm,s,'joint').loc[ds.ids].to_numpy() for s in range(3)])
        d=scores.mean(axis=0)
        x=d[ds.ib]-d[ds.ia]
        z=np.full_like(x,np.nan)
        for _,fit,held in folds:
            z[held]=ref.fit_slope(x[fit],ds.y[fit],ds.weight[fit])*x[held]
        fields[arm]=np.logaddexp(0.,z)-ds.y*z
        fields[arm+'_acc']=((1+np.sign(x))/2==ds.y).astype(float)
        np.testing.assert_allclose(np.average(fields[arm],weights=ds.weight),
                                   prior['models'][arm]['score_avg_refit'],atol=1e-11,rtol=0)
    pairs=experiment.PAIRS+[(a+'_acc',b+'_acc') for a,b in experiment.PAIRS]
    return {k:paired(ds,family,m,fields,pairs,2000) for k,m in masks.items()}


if __name__=='__main__':
    report=dict(full=evaluate(False),dan=evaluate(True))
    experiment.train.dump(experiment.ROOT/'ensemble_groups.json',report)
    for mode,groups in report.items():
        for name,row in groups.items():
            print(mode,name,row['pairs'],round(row['share'],5))
            for key in ['A-HA','A_acc-HA_acc','B-HA','C-A','C-B','D-C']:
                x=row['contrasts'][key]
                print(key,np.round([x['delta'],*x['account95'],x['leave_family']['min'],x['leave_family']['max']],7))
