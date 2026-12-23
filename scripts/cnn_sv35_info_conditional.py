"""E3 control. Additional history beyond h6 and local counts, on the same anchors."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dcr.cnn_sv35_raster import RasterCache
from scripts import cnn_sv35_info as info, cnn_sv35_info_decode as probe


def anchors(archive,charts):
    positions,labels = [],{}
    for i in charts:
        events = archive.events(i)
        n = archive.frames[i]
        p = np.bincount(np.rint(events[:,0]/10.).astype(np.int64)//2,minlength=(n+1)//2)
        t,ys = probe.targets(events,p,n,i)
        idx = np.searchsorted(np.flatnonzero(p),t)
        np.testing.assert_array_equal(np.flatnonzero(p)[idx],t)
        positions.append((i,idx,p[p>0]))
        for k,v in ys.items():
            labels.setdefault(k,[]).append(v)
    return positions,{k:np.concatenate(v) for k,v in labels.items()}


def estimate(obj,data):
    start = np.r_[0,obj['counts'].numpy().cumsum()]
    order = {i:j for j,i in enumerate(obj['ids'].tolist())}
    mass = obj['p'].numpy()
    sample = []
    for positions,y in data:
        ix = []
        for i,t,p in positions:
            j=order[i]
            np.testing.assert_array_equal(mass[start[j]:start[j+1]],p)
            ix.append(start[j]+t)
        ix=torch.from_numpy(np.concatenate(ix))
        x = {key:obj[key][ix].float().numpy() for key in info.READS}
        x['counts']=np.column_stack([y[k] for k in probe.LOCAL])
        sample.append((x,y))
    (x,y),(v,yv)=sample
    scores={}
    for fields in [('counts',),('h6',),('hA',),('counts','h6'),('counts','h6','hA'),
                   ('counts','h6','hA','h9'),('counts','h6','hA','h9','h12')]:
        def joined(arr):
            return np.column_stack([arr[k] for k in fields])
        scores['+'.join(fields)]=probe._fit(joined(x),joined(v),y,yv,probe.LONG)
    return scores


def main():
    archive = RasterCache(archive=Path('events.npz'))
    table=info.old.p4.chart_table().sort_index()
    ids={s:table.index[table.split==s].tolist() for s in ('train','val')}
    data=[anchors(archive,info.selected(ids,archive,part,count)) for part,count in [('train',1024),('val',512)]]
    for seed in (1,0,2):
        for arch,weights in info.WEIGHTS.items():
            f=info.ROOT/arch/str(seed)
            obj=torch.load(f/'frozen.pt',weights_only=True,map_location='cpu',mmap=True)
            assert obj['sha']==weights[seed]
            res=estimate(obj,data)
            print(arch,seed,[round(row['count_2to20s']['r2'],4) for row in res.values()],flush=True)
            report=dict(sha=weights[seed],source=info.old.train.digest(__file__),probes=res)
            (f/'conditional.json').write_text(json.dumps(report,indent=2,allow_nan=False))
            del obj


if __name__=='__main__':
    main()
