"""Recompute paired contrasts from the per-chart records and export compact tables."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]/'runs/cnn_p4_sv35/info_phase1'
ARCHS = ('H60','A2-160')


def sensitivity():
    records=[]
    curves={}
    for arch in ARCHS:
        data={}
        for seed in range(3):
            with np.load(ROOT/arch/str(seed)/'grad.npz') as z:
                times=abs(z['lag_ms'])
                for layer in ('h4','h6','hA','h9','h12','r'):
                    v = z[layer+'_rows'].astype(float)
                    keys = {'<=160':times<=160, '140:180':(times>=140)&(times<=180),
                            '300:340':(times>=300)&(times<=340),
                            '620:660':(times>=620)&(times<=660),
                            '>220':times>220,'>380':times>380,'>640':times>640, '>1320':times>1320,
                            '>8000':times>8000, 'past>8000':z['lag_ms']<-8000,
                            'future>8000':z['lag_ms']>8000}
                    for band,mask in keys.items():
                        data.setdefault((layer,band),[]).append(v[:,mask].sum(1))
        curves[arch]=data
    for key in curves['H60']:
        a,b=(np.array(curves[k][key]) for k in ARCHS)
        delta=b-a
        rng=np.random.default_rng(20261222)
        sample=rng.integers(a.shape[1],size=(5000,a.shape[1]))
        lo,hi=np.quantile(delta.mean(0)[sample].mean(1),[.025,.975])
        records.append(dict(layer=key[0],band=key[1],H60=a.mean(),A2=b.mean(),delta=delta.mean(),
                            low=lo,high=hi,**{f'seed{i}':float(row.mean()) for i,row in enumerate(delta)}))
    pd.DataFrame(records).to_csv(ROOT/'paired_gradient.csv',index=False)


def extra():
    table=[]
    types=[]
    for arch in ARCHS:
        for seed in range(3):
            f=ROOT/arch/str(seed)
            ref=json.loads((f/'repr.json').read_text())
            kind=json.loads((f/'kind.json').read_text())
            assert kind['sha']==ref['sha']
            source=Path(__file__).with_name('cnn_sv35_info_kind.py')
            assert kind['source']==hashlib.sha256(source.read_bytes()).hexdigest()
            for layer,metrics in kind['probes'].items():
                for target,values in metrics.items():
                    if target=='chord_size':
                        np.testing.assert_allclose(values['r2'],ref['decode']['probes'][layer][target]['r2'],
                                                   atol=1e-6,rtol=0)
                    else:
                        types.append(dict(arch=arch,seed=seed,layer=layer,target=target,**values))
            check=json.loads((f/'conditional.json').read_text())
            assert check['sha']==ref['sha']
            source=Path(__file__).with_name('cnn_sv35_info_conditional.py')
            assert check['source']==hashlib.sha256(source.read_bytes()).hexdigest()
            for inputs,targets in check['probes'].items():
                for t,val in targets.items():
                    diff=None
                    if inputs in ('h6','hA'):
                        # The full BF16 cache and the representation subset use different batch shapes.
                        baseline=ref['decode']['probes'][inputs][t]['r2']
                        diff=val['r2']-baseline
                        np.testing.assert_allclose(val['r2'],baseline,atol=1e-6,rtol=0)
                    table.append(dict(arch=arch,seed=seed,inputs=inputs,target=t,vs_subset_r2=diff,**val))
    df=pd.DataFrame(table)
    df.to_csv(ROOT/'conditional.csv', index=False)
    pd.DataFrame(types).to_csv(ROOT/'note_kind.csv', index=False)
    # Equal spectrum sampling in the PCA subset. Record pair inversions on the subset only.
    rows=[]
    for arch in ARCHS:
        for seed in range(3):
            with np.load(ROOT/arch/str(seed)/'repr.npz') as z:
                base=z['base'].astype(float)
                ia,ib=np.triu_indices(len(base),1)
                for layer in ('conv1','conv2','h0','h3','h6','hA','h9','h12'):
                    for k in (16,32,48,64):
                        pred=z[f'{layer}_{k}']
                        x=pred[ia]-pred[ib]
                        y=base[ia]-base[ib]
                        rows.append(dict(arch=arch,seed=seed,layer=layer,k=k,
                                         inversion=float((np.sign(x)!=np.sign(y)).mean()),
                                         n=len(base),pairs=len(y)))
    pd.DataFrame(rows).to_csv(ROOT/'compression_order.csv',index=False)


if __name__=='__main__':
    sensitivity()
    extra()
