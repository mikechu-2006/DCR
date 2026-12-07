#!/usr/bin/env python3
"""Cache positive-mass v2 split-protocol token states for readout fitting."""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(ROOT),str(ROOT/'data2vec_main'),str(ROOT/'scripts')]
from extract_full_chart_embed import EmbDataset,collate,ARMS
from dcr.full_chart_encoder import FullChartModel
from d2v_main.config import load_config
from d2v_main.attributes import ChannelSpec

def main():
    p=argparse.ArgumentParser();p.add_argument('--ckpt',required=True);p.add_argument('--out',required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,required=True);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    man=pd.read_parquet(ROOT/'data/processed/full_chart_segments.parquet').sort_values(['beatmap_id','segment_idx']); ids=sorted(man.beatmap_id.unique())[a.shard::a.shards]
    if a.limit:ids=ids[:a.limit]
    man=man[man.beatmap_id.isin(ids)].reset_index(drop=True)
    cfg=load_config(ROOT/'data2vec_main/configs/audio_style_a20.yaml');spec=ChannelSpec.from_config(cfg); ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); assert ck['args']['arm']=='s512l'
    model=FullChartModel(**ARMS['s512l'],dropout=float(ck['args'].get('dropout',.1)),in_channels=spec.n_channels,max_frames=23000,window=128);model.load_state_dict(ck['model']);model.cuda().eval()
    ds=EmbDataset(man,spec,int(cfg['data']['frame_hz']),float(cfg['data']['gaussian_sigma_ms']));loader=DataLoader(ds,batch_size=4,num_workers=4,collate_fn=collate,pin_memory=True)
    curr=None; hs=[]; ps=[]; split=None; nseg=0; done=0; t=time.time()
    def save():
        if curr is None:return
        hh=np.concatenate(hs); pp=np.concatenate(ps)
        np.savez_compressed(out/f'chart_{curr}.npz',id=np.int64(curr),split=split,positive_h=hh,positive_p=pp,n_segments=nseg)
        if a.limit and nseg==1:
            refpath=ROOT/'results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/post_v2/emb'/f'emb_{split}.npz'
            ref=np.load(refpath); idx=np.flatnonzero(ref['ids']==curr); assert len(idx)==1
            z=(hh.astype(np.float32)*pp[:,None]).sum(0); z/=np.linalg.norm(z); target=ref['z'][idx[0]]; cos=float(z@target)
            print('REFERENCE',curr,'cosine',cos,flush=True); assert cos>0.9999
    for batch in loader:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): h,_,_=model.forward_student(batch['x'].cuda(non_blocking=True),batch['valid'].cuda(non_blocking=True))
        h=h.float().cpu().numpy();mass=batch['p'].numpy()
        for j,b in enumerate(batch['bid']):
            if curr!=b:
                save();done+=curr is not None; curr=b;hs=[];ps=[];nseg=0;split=batch['split'][j]
            valid=int(batch['valid'][j]); mask=mass[j,:valid]>0
            hs.append(h[j,:valid][mask].astype(np.float16));ps.append(mass[j,:valid][mask]);nseg+=1
        if done and done%100==0:print(f'charts={done}/{len(ids)} elapsed={time.time()-t:.1f}',flush=True)
    save(); print(f'DONE charts={len(ids)} seconds={time.time()-t:.1f}',flush=True)
if __name__=='__main__':main()
