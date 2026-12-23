"""A995 joint comparison. Validate before test, with identical folds and frozen B gap bins."""
from pathlib import Path
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_noise90_train as run, cnn_sv35_old90_eval as e
from scripts import cnn_sv35_nocap_val as cv
from scripts.master_table_fixed180 import player_spearman

OUT = run.ROOT/'evaluation'
METRICS = ('bt','sat','sat0','noise','acc')
MODES = {'full04':(False,.4),'dan04':(True,.4),'dan06':(True,.6)}


def audit():
    report={}
    ids=e.p4.chart_table()
    ctx=(None,dict(train=ids.index[ids.split=='train'].tolist()),None,None,e.read(run.exp.base.moments.STATS))
    for i in range(3):
        control=e.folder('Old90',i)
        info=e.read(control/'result.json')
        folder=run.ROOT/'C'/str(i)
        built=run.build((*ctx,dict(seed=i)))
        e.check(report,folder,built)
        if not run.job.check(control,info['config']):
            raise ValueError(control)
        for k in ('schedule','plan','offset','total_views','parent','parent_state','steps','recipe',
                  'protocol','stats','sources','jitter','random_mirror','power','scale','od_input','sv'):
            if info['config'][k]!=built[1][k]:
                raise ValueError(f'Unpaired {k}')
        if e.sha(folder/'queries.npz')!=e.read(folder/'verified.json')['queries']:
            raise ValueError('Invalid scan')
        k,eps=e.read(folder/'result.json')['link']
        if not (.5<=k<=3 and 0<=eps<=.3):
            raise ValueError('Invalid link')
        report[str(i)]=dict(initial=built[1]['initial_link'],final=[k,eps],control=e.sha(control/'final.pt'),
                            queries=e.sha(folder/'queries.npz'))
    return report


def read_scores(ds, a, pilot):
    rows={}
    for arm in ('A','B') if pilot else ('B','C'):
        rows[arm]={}
        for i in range(3):
            if pilot:
                if ds.split!='val' or a!=.4:
                    raise ValueError('U 500k checkpoints have only fixed validation scores')
                path=e.p4.RUN_DIR/'equiv/readout/U'/str(i) if arm=='A' else e.folder('Old50',i)
                if arm=='A':
                    u=e.read(path/'result.json')['config']
                    b=e.read(e.folder('Old50',i)/'result.json')['config']
                    assert u['through']==b['schedule'] and u['objective']=='heteroscedastic_bt'
                    for field in ('plan','seed','offset','steps','total_views','scale','protocol','jitter','random_mirror'):
                        assert u[field]==b[field]
            else:
                folder=run.ROOT/'C'/str(i)
                path=e.folder('Old90',i) if arm=='B' else folder
            info=e.read(path/'result.json')
            csv=path/f'{ds.split}_scores.csv'
            assert e.sha(csv)==info['files'][csv.name]
            d,u=e.audit.predictions(path,ds.ids,ds.split)
            if not pilot:
                with np.load(folder/'queries.npz',allow_pickle=False) as z:
                    assert int(z['seed'])==i and str(z[arm+'_model'])==info['files']['final.pt']
                    np.testing.assert_array_equal(z[ds.split+'_ids'],ds.ids)
                    check,d6=z[arm+'_'+ds.split].astype(float).T
                    np.testing.assert_allclose(check,d,rtol=0,atol=1e-6)
                    if not (np.isfinite(d6).all() and np.all(d6<check)):
                        raise ValueError('Invalid 0.6 score')
                    if a==.6:
                        d=d6
            rows[arm][str(i)]=np.stack([d,u])
        rows[arm]['ensemble']=np.mean(list(rows[arm].values()),axis=0)
    return rows


def masks(ds,ref,dan):
    gap=np.abs(ref[ds.ib]-ref[ds.ia])
    out=dict(all=np.ones(len(ds.y),bool),lt1=gap<1,lt3=gap<3,ge3=gap>=3,ge6=gap>=6)
    if dan:
        out['near']=e.target.near_threshold(ds)
        rows=ds.rows
        i,j=np.concatenate([g[np.array(np.triu_indices(len(g),1))] for g in
                           rows.groupby('player_id',sort=False).indices.values() if len(g)>1],axis=1)
        loss=rows.loss.to_numpy(float)
        passed=loss<=np.log1p(-.965)
        close=(loss>=np.log1p(-.970)) & (loss<=np.log1p(-.960))
        out['core']=(close[i]&close[j])[passed[i]!=passed[j]]
        assert np.all(~out['core']|out['near'])
        if ds.split=='test':
            assert (out['near'].sum(),out['core'].sum())==(37520,9388)
    return {k:m for k,m in out.items() if m.any()}


def evaluate(ds,dan,outputs,locked=None):
    val=ds.split=='val'
    if val!=(locked is None):
        raise ValueError('Calibration split')
    family=e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds=cv.family_folds(ds,family) if val else None
    arms=list(outputs)
    ref,other=arms
    groups=masks(ds,outputs[ref]['ensemble'][0],dan)
    pairs=[(other+'_'+k,ref+'_'+k) for k in METRICS]
    pairs.extend([(a+'_noise',a+'_sat') for a in arms])
    pairs.append((other+'_noise',ref+'_sat'))
    result=dict(members={},params={})
    for name,seeds in [('single',('0','1','2')),('ensemble',('ensemble',))]:
        fields={}
        for seed in seeds:
            member=result['members'][seed]={}
            for arm,scores in outputs.items():
                pred=scores[seed]
                diff=e.ev.oriented(ds,pred)
                if val:
                    values,_=cv.crossfit(ds,folds,pred,mixture=False)
                    result['params'][arm+seed]=e.ev.fit_links(diff,ds.y,ds.weight)
                else:
                    values=e.ev.losses(diff,ds.y,locked['params'][arm+seed])
                member[arm]={}
                for k in METRICS:
                    x=values[k]
                    key=arm+'_'+k
                    if key not in fields:
                        fields[key]=np.zeros_like(x)
                    fields[key]+=x/len(seeds)
                    member[arm][k]=float(np.average(x,weights=ds.weight))
                if not dan:
                    member[arm]['spearman']=player_spearman(pred[0],ds.rows,ds.pos)[0]
        result[name]={g:e.ev.paired(ds,family,mask,fields,pairs,2000) for g,mask in groups.items()}
        print(ds.split,dan,name,result[name]['all']['metrics'],flush=True)
    return result


def main(pilot):
    os.umask(0o077)
    OUT.mkdir(exist_ok=True,parents=True)
    report=dict(protocol=e.p4.PROTOCOL,source=e.sha(__file__),files={} if pilot else audit(),modes={})
    path=OUT/('A50_B50_val.json' if pilot else 'val_fit.json')
    for split in (['val'] if pilot else ['val','test']):
        lock=None
        if split=='test':
            lock=e.read(path)
            report=dict(locked=e.sha(path),modes={})
        for mode,(dan,a) in MODES.items():
            if pilot and a!=.4:
                continue
            ds=e.p4.evaluation(split,dan=dan)
            outputs=read_scores(ds,a,pilot)
            row=evaluate(ds,dan,outputs,None if lock is None else lock['modes'][mode])
            if a==.4:
                if pilot:
                    ref=e.read(e.p4.RUN_DIR/'midtrain/evaluation/a995_bt_vs_sat50_val.json')['dan' if dan else 'full']
                    for k,v in ref['metrics'].items():
                        np.testing.assert_allclose(row['ensemble']['all']['metrics'][k],v,atol=1e-10,rtol=0)
                else:
                    prev=e.read(e.OUT/('val_fit.json' if split=='val' else 'heldout.json'))
                    for agg in ('ensemble','single'):
                        ref=prev['modes']['dan' if dan else 'full']['metrics'][agg]['all']['metrics']
                        for metric in ('sat','acc','bt'):
                            np.testing.assert_allclose(row[agg]['all']['metrics']['B_'+metric],
                                                       ref['Old90.'+metric],atol=1e-10,rtol=0)
            report['modes'][mode]=row
        e.ev.write(path if split=='val' else OUT/'heldout.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true',help='Validate the pipeline on existing U and Old50')
    main(parser.parse_args().pilot)
