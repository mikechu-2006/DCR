"""E2 distance-balanced control. Each slot is dense in one of two variants per condition."""
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_info_edits as ed

COMBINATIONS={'near':(0,1,2),'far':(3,4,5),'even':(0,2,4),'odd':(1,3,5)}


def cases():
    for chart,_,center,high,low in ed.templates():
        for name,full in COMBINATIONS.items():
            parts=[center]
            for sign in (-1,1):
                for i in range(6):
                    tile=high if i in full else low
                    parts.append(ed.offset(tile,sign*(3000+i*2000)))
            for mirror in (0,1):
                events=np.vstack(parts)
                if mirror:
                    events[:,1]=3-events[:,1]
                for phase in ed.PHASES:
                    yield dict(chart=chart,variant=name,phase_ms=phase,mirror=mirror),15000,events


def main():
    torch.set_num_threads(2)
    os.umask(0o077)
    out = ed.ROOT/'replication'
    ed.SOURCES = tuple(json.loads((out/'summary.json').read_text())['charts'])
    items=list(cases())
    allrows=[]
    for arch in ed.ARCHS:
        for seed in range(3):
            net,_ = ed.load(arch,seed)
            allrows.extend(dict(architecture=arch,seed=seed,**r) for r in ed.measure(net,items))
            print(arch,seed,len(allrows),flush=True)
    raw = pd.DataFrame(allrows)
    raw.to_csv(out/'balanced_raw.csv',index=False)
    ix=['architecture','seed','chart','mirror','phase_ms']
    assert raw.groupby(ix).notes.nunique().eq(1).all()
    scores = raw.set_index(ix+['variant'])[['r','d']].unstack()
    def v(k):
        return scores.xs(k,axis=1,level=1)
    rows = (v('near')+v('far')-v('even')-v('odd'))*.5
    first=pd.read_csv(out/'raw.csv').query("experiment=='continuity'")
    for k,orig in [('near','continuous'),('odd','split')]:
        d=first.loc[first.variant==orig].set_index(ix)[['r','d']].sort_index()
        np.testing.assert_allclose(v(k).sort_index(),d,rtol=0,atol=2e-5)
    rows.to_csv(out/'balanced.csv')
    report = dict(script=ed.bb.old.train.digest(__file__),cases=len(allrows),results={})
    for arch,g in rows.groupby(level='architecture'):
        line=g.groupby(level='chart').mean().to_numpy()
        sample=np.random.default_rng(20261222).integers(len(line),size=(5000,len(line)))
        report['results'][arch]={k:dict(mean=float(line[:,j].mean()),
            interval=np.percentile(line[sample,j].mean(1),[2.5,97.5]).tolist(),
            positive=int((line[:,j]>0).sum()),by_seed=g[k].groupby(level='seed').mean().tolist())
            for j,k in enumerate(('r','d'))}
    print(report)
    (out/'balanced.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
