"""E3 additional check: distinguish new short taps and hold heads from ongoing holds."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_sv35_raster import RasterCache
from scripts import cnn_sv35_info as info, cnn_sv35_info_decode as decoder


def kinds(events, t):
    starts, _, ends = np.asarray(events).T
    idx = np.rint(starts/10.).astype(np.int64)//2
    n = max(idx)+1
    taps, heads = [np.bincount(idx[mask], minlength=n)[t] for mask in (ends<0, ends>=0)]
    assert (taps+heads>0).all()
    return dict(tap_present=(taps>0).astype(float), head_present=(heads>0).astype(float),
                head_single=np.where(taps+heads==1,heads,np.nan))


@torch.inference_mode()
def run(arch, seed, archive):
    net, inputs, ids, sha = info.load(arch,seed)
    directory=info.ROOT/arch/str(seed)
    base=json.loads((directory/'repr.json').read_text())
    assert base['sha']==sha
    features={}
    hooks=info.collect(net,decoder.LAYERS,features)
    sets=[]
    for split,count in (('train',1024),('val',512)):
        subset=info.selected(ids,inputs,split,count)
        with np.load(directory/'repr.npz') as z:
            np.testing.assert_array_equal(subset,z[split+'_ids'])
        sample={key:[] for key in decoder.LAYERS}
        labels={}
        for g in info.old.train.groups(subset,inputs.frames,180000):
            batch=inputs.batch(g)
            info.forward(net,batch)
            i,j=[],[]
            for a,bid in enumerate(g):
                ev=archive.events(bid)
                t,y=decoder.targets(ev,batch[2][a].numpy(),archive.frames[bid],bid)
                i.extend([a]*len(t))
                j.extend(t)
                for k,v in dict(chord_size=y['chord_size'],**kinds(ev,t)).items():
                    labels.setdefault(k,[]).append(v)
            i,j=(torch.tensor(x,dtype=torch.long,device=info.DEV) for x in (i,j))
            for k in sample:
                sample[k].append(features[k][i,j].float().cpu().numpy())
            features.clear()
        sets.append(({k:np.concatenate(v) for k,v in sample.items()},
                     {k:np.concatenate(v) for k,v in labels.items()}))
    for h in hooks:
        h.remove()
    (x,y),(v,w)=sets
    result=dict(sha=sha,source=info.old.train.digest(__file__),probes={})
    for k in decoder.LAYERS:
        scores=decoder._fit(x[k],v[k],y,w,y.keys())
        np.testing.assert_allclose(scores['chord_size']['r2'],base['decode']['probes'][k]['chord_size']['r2'],
                                   rtol=0,atol=1e-6)
        result['probes'][k]=scores
    (directory/'kind.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(arch,seed,[round(v['head_single']['r2'],4) for v in result['probes'].values()],flush=True)


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(min(1.,14*2**30/torch.cuda.get_device_properties(0).total_memory))
    assert info.old.train.digest(Path('events.npz'))==info.exp.aug.eq.EVENTS
    archive=RasterCache(archive=Path('events.npz'))
    for seed in range(3):
        for arch in info.WEIGHTS:
            run(arch,seed,archive)
