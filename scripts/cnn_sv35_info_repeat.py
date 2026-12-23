"""E2 post-hoc replication of continuity and time direction on disjoint families."""
from pathlib import Path
import json
import os
import sys

import pandas as pd
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_info_edits as ed


def select():
    table=ed.p4.chart_table().query("split=='val' and notes>=1200 and notes<=2400")
    used=set(table.loc[list(ed.SOURCES)].beatmapset_id)
    other=[]
    for i in np.random.default_rng(20261222).permutation(table.index):
        row=table.loc[i]
        if row.beatmapset_id in used:
            continue
        ev=ed.raster._events(ed.p4.history.OSU_DIR/f'{i}.osu',row.checksum,row.notes)
        if (ev[:,2]!=-1).any():
            continue
        other.append(int(i))
        used.add(row.beatmapset_id)
        if len(other)==32:
            break
    return tuple(other)


def main():
    os.umask(0o077)
    torch.set_num_threads(2)
    ed.SOURCES=select()
    print('templates',len(ed.SOURCES),flush=True)
    assert len(ed.SOURCES)>=8
    ed.GAPS=()
    ed.CONTRASTS={k:v for k,v in ed.CONTRASTS.items() if k!='gap'}
    out=ed.ROOT/'replication'
    out.mkdir(parents=True,exist_ok=True)
    cases=[item for chart,_,center,high,low in ed.templates() for item in ed.cases(chart,center,high,low)]
    data=[]
    for arch in ed.ARCHS:
        for seed in range(3):
            net,_=ed.load(arch,seed)
            data.extend(dict(architecture=arch,seed=seed,**row) for row in ed.measure(net,cases))
            print(arch,seed,len(data),flush=True)
    raw=pd.DataFrame(data)
    paired=ed.contrasts(raw)
    chart=paired.groupby(['architecture','experiment','chart'])[['r','d']].mean()
    seed=paired.groupby(['architecture','experiment','seed'])[['r','d']].mean()
    chart.to_csv(out/'by_chart.csv')
    seed.to_csv(out/'by_seed.csv')
    paired.to_csv(out/'paired.csv',index=False)
    raw.to_csv(out/'raw.csv',index=False)
    report={'charts':ed.SOURCES,'count':len(raw),'script':ed.bb.old.train.digest(__file__),
            'protocol':ed.bb.old.train.digest(ed.__file__),'metrics':{}}
    for key,g in chart.groupby(level=[0,1]):
        rng=np.random.default_rng(20261222)
        values=g.to_numpy()
        boot=values[rng.integers(len(values),size=(5000,len(values)))].mean(1)
        report['metrics']['/'.join(key)]={k:dict(mean=values[:,j].mean(),positive=int((values[:,j]>0).sum()),
            interval=np.percentile(boot[:,j],[2.5,97.5]).tolist()) for j,k in enumerate(['r','d'])}
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['metrics'])


if __name__=='__main__':
    main()
