"""Finite input masking for the pre-attention vector. Not a shorter trained CNN."""
from pathlib import Path
import sys
import numpy as np
import torch
import pandas as pd
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front_gradient as g


@torch.inference_mode()
def main():
    a=np.load(g.ROOT/'S8_pre.npz')
    audit=g.f.ev.job.read(g.f.ROOT/'validation.json')['audit']
    cache=g.f.ev.p4.ChartCache()
    x=torch.stack([cache.batch([int(bid)])[0][0,:12,2*t-160:2*t+162].clone()
                   for bid,t in zip(a['ids'],a['tokens'],strict=True)])
    x=F.pad(x,(0,0,0,3))
    lags=(torch.arange(x.size(2))-160).abs()*10
    rows=[]
    for name in g.ARMS:
        parts=[]
        for seed in range(3):
            net=g.load(name,seed,audit)
            local=net.local

            def embed(xx):
                h=xx
                for layer in (local.conv1,local.conv2,local.conv3):
                    h=F.gelu(layer(h))
                h=local.norm(h.transpose(1,2).contiguous())
                valid=torch.ones_like(h[:,:,:1],dtype=torch.bool)
                for block in local.blocks:
                    h=block(h,valid)
                return h[:,80]

            base=embed(x)
            diffs=[]
            for radius in (160,220,320,380,480,640,800,1320):
                masked=embed(x*(lags<=radius))
                rel=(base-masked).norm(dim=1)/base.norm(dim=1)
                assert rel.isfinite().all()
                if radius>=60+20*sum(net.dilations):
                    assert rel.max()<1e-6
                diffs.append(rel.numpy())
            parts.append(diffs)
        vals=np.asarray(parts)
        for s,v in enumerate([*vals,vals.mean(0)]):
            for radius,r in zip((160,220,320,380,480,640,800,1320),v,strict=True):
                rows.append(dict(arm=name,seed=s if s<3 else 'mean',radius=radius,
                                 mean=r.mean(),median=np.median(r),p90=np.quantile(r,.9),maximum=r.max()))
        print(name,rows[-3])
    pd.DataFrame(rows).to_csv(g.ROOT/'masked.csv',index=False)


if __name__=='__main__':
    main()
