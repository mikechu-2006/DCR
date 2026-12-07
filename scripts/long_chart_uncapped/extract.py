#!/usr/bin/env python3
"""Exact layerwise S512-L inference for previously segmented retained intervals."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'data2vec_main'),str(ROOT/'scripts')]
from dcr.full_chart_encoder import FullChartModel, _block_mask
from dcr.full_chart_data import build_roll, judgement_mass
from d2v_main.attributes import ChannelSpec
from d2v_main.charts import ChartStore
from d2v_main.config import load_config
from step2_chart_encoder import ChartCache

def global_block(blk, g, x):
    # Native block semantics: global queries attend to all chart keys and globals.
    h=blk.norm1(torch.cat((x,g),dim=1)); gh=h[:,-g.shape[1]:]
    w,b=blk.self_attn.in_proj_weight,blk.self_attn.in_proj_bias
    d=g.shape[-1]; nh=blk.self_attn.num_heads; dh=d//nh
    q=F.linear(gh,w[:d],b[:d]).view(1,-1,nh,dh).transpose(1,2)
    k=F.linear(h,w[d:2*d],b[d:2*d]).view(1,-1,nh,dh).transpose(1,2)
    v=F.linear(h,w[2*d:],b[2*d:]).view(1,-1,nh,dh).transpose(1,2)
    a=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(1,-1,d)
    y=g+blk.dropout1(blk.self_attn.out_proj(a))
    return y+blk.dropout2(blk.linear2(blk.dropout(F.gelu(blk.linear1(blk.norm2(y))))) )

def stream(model,x,chunk):
    # One conv over the retained interval preserves padding, stride phase and PE.
    f=model.pos(model.conv(x)); n=f.shape[1]; g=None
    for i,blk in enumerate(model.blocks):
        if i==model.local_layers: g=model.student_globals
        newg=global_block(blk,g,f) if g is not None else None
        out=[]
        for s in range(0,n,chunk):
            e=min(n,s+chunk); a=max(0,s-model.window); b=min(n,e+model.window)
            local=f[:,a:b]; valid=torch.tensor([b-a],device=x.device)
            bm=_block_mask('local',1,model.heads,b-a,valid,x.device,window=model.window)
            h=blk(local,bm); out.append(h[:,s-a:e-a])
        f=torch.cat(out,dim=1); g=newg
    return model.norm(f),model.norm(g)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--ckpt',required=True); p.add_argument('--manifest',required=True); p.add_argument('--out',required=True); p.add_argument('--chunk',type=int,default=4096); p.add_argument('--shard',type=int,default=0); p.add_argument('--shards',type=int,default=1); p.add_argument('--limit',type=int,default=0); p.add_argument('--validate',action='store_true'); args=p.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    man=pd.read_parquet(args.manifest); groups=list(man.groupby('beatmap_id',sort=True)); groups=[(b,g) for j,(b,g) in enumerate(groups) if len(g)>1 and j%args.shards==args.shard]
    if args.validate: groups=[(b,g) for b,g in groups if int(g.end_frame.max()-g.start_frame.min())<=46000]
    if args.limit: groups=groups[:args.limit]
    cfg=load_config(ROOT/'data2vec_main/configs/audio_style_a20.yaml'); spec=ChannelSpec.from_config(cfg)
    ck=torch.load(args.ckpt,map_location='cpu',weights_only=False); assert ck['args']['arm']=='s512l'
    maxn=max((int(g.end_frame.max()-g.start_frame.min())+1)//2 for _,g in groups)
    model=FullChartModel(dim=512,layers=8,heads=8,ff_mult=4,dropout=float(ck['args'].get('dropout',.1)),in_channels=spec.n_channels,conv_hidden=256,max_frames=maxn,local_layers=4,window=128,global_tokens=32,global_feedback=False)
    model.load_state_dict(ck['model']); model.cuda().eval()
    store=ChartStore(ROOT/'data/osu_cache',ids=[int(b) for b,_ in groups]); cache=ChartCache(store,int(cfg['data']['frame_hz']),800,float(cfg['data']['gaussian_sigma_ms']),100,spec=spec)
    results=[]; t=time.time()
    for j,(bid,rows) in enumerate(groups):
        start,end=int(rows.start_frame.min()),int(rows.end_frame.max()); roll=build_roll(cache,int(bid),start,end); nt=(roll.shape[1]+1)//2
        events,_=cache.get(int(bid)); mass=judgement_mass(events,nt,start_frame=start,end_frame=end)
        # Match v2 collate's even raw-frame zero padding.
        if roll.shape[1]%2: roll=np.pad(roll,((0,0),(0,1)))
        x=torch.from_numpy(roll).unsqueeze(0).cuda()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            h,g=stream(model,x,args.chunk)
            if args.validate and nt<=23000:
                full,fg,_=model.forward_student(x,torch.tensor([nt],device='cuda'))
                delta=(h.float()-full.float()).abs(); gd=(g.float()-fg.float()).abs()
                print('VALIDATE',bid,'token_max',float(delta.max()),'token_mean',float(delta.mean()),'global_max',float(gd.max()),'global_mean',float(gd.mean()),flush=True)
                assert float(delta.mean())<0.02 and float(delta.max())<0.25 and float(gd.mean())<0.02 and float(gd.max())<0.25, 'stream/full validation failed'
        hf=h[0].float().cpu().numpy(); gf=g[0].float().mean(0).cpu().numpy(); z=(hf*mass[:,None]).sum(0)/max(mass.sum(),1e-9); zm=hf.mean(0)
        norm=lambda a:a/max(np.linalg.norm(a),1e-9)
        np.savez_compressed(out/f'chart_{bid}.npz',id=np.int64(bid),split=str(rows.split.iloc[0]),z=norm(z),zmean=norm(zm),zg=norm(gf),mass=mass.sum(),ntok=nt,n_segments=len(rows),start=start,end=end,positive_h=hf[mass>0].astype(np.float16),positive_p=mass[mass>0])
        results.append(int(bid)); print(f'chart {j+1}/{len(groups)} bid={bid} nt={nt} elapsed={time.time()-t:.1f}s',flush=True)
    (out/f'done_{args.shard}.json').write_text(json.dumps({'ids':results,'ckpt':args.ckpt,'step':ck.get('step'),'elapsed':time.time()-t},indent=2))
if __name__=='__main__': main()
