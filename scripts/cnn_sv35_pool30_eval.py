"""Reproduce HA30 out-of-fold BT evaluation. No test set reads."""
from pathlib import Path
import os
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_pool30_train as run, cnn_sv35_equiv_summary as ref
from scripts import cnn_sv35_nocap_old_target as target

ROOT,job,train=run.ROOT,run.job,run.train
PAIRS=[('A','HA'),('B','HA'),('C','HA'),('D','HA'),('C','A'),('C','B'),('D','C')]


def verified(arm,seed,stage):
    origin=ref.ROOT/'HA'/str(seed)/stage
    cfg=job.read(origin/'result.json')['config']
    folder=origin
    if arm!='HA':
        folder=ROOT/arm/'A'/str(seed)/stage
        if not (folder/'result.json').exists():
            return None
        other=job.read(folder/'result.json')['config']
        for k in ('arm','schedule','plan','steps','offset','objective','scale','stats','precision','power',
                  'jitter','random_mirror','od_input','sv','events','end_lr','parameters','protocol','seed'):
            if cfg[k]!=other[k]:
                raise ValueError((folder,k))
        assert (other['ln_half'],other['sigma_ms'])==run.ARMS[arm]
        assert other['pool_source']==train.digest(run.__file__)
        if stage=='warm':
            assert other['initial']==cfg['initial']
        else:
            assert other['parent']==train.digest(folder.parent/'warm/final.pt')
        cfg=other
    if not job.check(folder,cfg):
        raise ValueError(folder)
    return pd.read_csv(folder/'val_scores.csv',float_precision='round_trip').set_index(
        'beatmap_id',verify_integrity=True).score


def evaluate(stage):
    rows={arm:{s:v for s in range(3) if (v:=verified(arm,s,stage)) is not None}
          for arm in ['HA',*run.ARMS]}
    result={}
    for mode in ('full','dan'):
        ds=ref.p4.evaluation('val',dan=mode=='dan')
        family=ref.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        folds=list(ref.make_folds(ds,family,'family'))
        scores={k:{s:x.loc[ds.ids].to_numpy() for s,x in table.items()} for k,table in rows.items()}
        with patch.object(ref,'PAIRS',PAIRS):
            data=ref.analyze(ds,family,folds,scores)
        if stage=='joint':
            past=job.read(ref.ROOT/'summary.json')[mode]['models']['HA']
            for key in ('oof','oof_mean','score_avg_refit'):
                np.testing.assert_allclose(data['models']['HA'][key],past[key],atol=1e-10,rtol=0)
        masks={'all':np.ones(len(ds.y),bool)}
        if mode=='dan':
            masks['near']=target.near_threshold(ds)
        for k,members in scores.items():
            if len(members)!=3:
                continue
            d=np.mean(list(members.values()),axis=0)
            acc=((1+np.sign(d[ds.ib]-d[ds.ia]))/2==ds.y)
            data['models'][k]['ensemble_acc']={name:float(np.average(acc[m],weights=ds.weight[m]))
                                               for name,m in masks.items()}
        print(stage,mode,{k:(len(v['by_seed']),v['oof'],v.get('score_avg_refit')) for k,v in data['models'].items()})
        result[mode]=data
    return result


if __name__=='__main__':
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    report={key:evaluate(key) for key in ('warm','joint')}
    train.dump(ROOT/'validation.json',report)
