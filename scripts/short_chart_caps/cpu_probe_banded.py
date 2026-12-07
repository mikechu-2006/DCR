#!/usr/bin/env python3
"""Measure S512-L CPU inference and compare two unchanged v2 GPU vectors."""
import sys,time,json
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'data2vec_main'),str(ROOT/'scripts')]
from extract_full_chart_embed import EmbDataset,collate,ARMS
from dcr.full_chart_encoder import FullChartModel
import dcr.full_chart_encoder as enc
import torch.nn.functional as F
from d2v_main.config import load_config
from d2v_main.attributes import ChannelSpec

torch.set_num_threads(24)
NCHART=0
def banded(q,k,v,block_mask):
    assert q.shape[0]==1
    n=NCHART; total=q.shape[2]; parts=[]
    for start in range(0,n,128):
        end=min(n,start+128); a=max(0,start-128); b=min(n,end+128)
        mask=(torch.arange(start,end)[:,None]-torch.arange(a,b)[None,:]).abs()<=128
        parts.append(F.scaled_dot_product_attention(q[:,:,start:end],k[:,:,a:b],v[:,:,a:b],attn_mask=mask))
    if total>n: parts.append(F.scaled_dot_product_attention(q[:,:,n:total],k[:,:,:total],v[:,:,:total]))
    return torch.cat(parts,dim=2)
enc._flex_attn=banded
m=pd.read_parquet(ROOT/'data/processed/full_chart_segments.parquet');single=m[m.n_segments==1];chosen=[]
for lo,hi in [(45,60),(180,210)]:
    cand=single[((single.end_frame-single.start_frame)>=lo*100)&((single.end_frame-single.start_frame)<=hi*100)]; assert len(cand);chosen.append(cand.iloc[0])
cfg=load_config(ROOT/'data2vec_main/configs/audio_style_a20.yaml');spec=ChannelSpec.from_config(cfg)
ckpt=ROOT/'results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/checkpoints/best.pt';ck=torch.load(ckpt,map_location='cpu',weights_only=False)
model=FullChartModel(**ARMS['s512l'],dropout=float(ck['args'].get('dropout',.1)),in_channels=spec.n_channels,max_frames=23000,window=128);model.load_state_dict(ck['model']);model.eval();ds=EmbDataset(pd.DataFrame(chosen),spec,int(cfg['data']['frame_hz']),float(cfg['data']['gaussian_sigma_ms']))
refdir=ROOT/'results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/post_v2/emb';res=[]
for i in range(len(ds)):
    row=ds[i];batch=collate([row]);NCHART=int(batch['valid'][0]);t=time.time()
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):h,g,_=model.forward_student(batch['x'],batch['valid'])
    h=h.float();p=batch['p'].float();z=(h*p.unsqueeze(-1)).sum(1).numpy()[0];z/=np.linalg.norm(z);ref=np.load(refdir/f'emb_{row["split"]}.npz');j=np.flatnonzero(ref['ids']==row['bid']);assert len(j)==1;cos=float(z@ref['z'][j[0]]);elapsed=time.time()-t
    item={'id':row['bid'],'tokens':int(row['valid']),'seconds':elapsed,'tokens_per_second':int(row['valid'])/elapsed,'z_cosine':cos};res.append(item);print(json.dumps(item),flush=True);assert cos>0.9999
out=ROOT/'results/short_chart_caps_210_60_20261205/cpu_probe_banded.json';out.write_text(json.dumps(res,indent=2)+'\n')
