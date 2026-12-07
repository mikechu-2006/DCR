#!/usr/bin/env python3
"""Joint v2-compatible pooled and positive-token extraction for cap variants."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'data2vec_main'),str(ROOT/'scripts')]
from extract_full_chart_embed import EmbDataset,collate,ARMS
from dcr.full_chart_encoder import FullChartModel
import dcr.full_chart_encoder as enc
import torch.nn.functional as F

torch.set_num_threads(24)
NCHART=0
def banded(q,k,v,block_mask):
    assert q.shape[0]==1
    n=NCHART; total=q.shape[2]; parts=[]
    for start in range(0,n,128):
        end=min(n,start+128); a=max(0,start-128); b=min(n,end+128)
        mask=(torch.arange(start,end)[:,None]-torch.arange(a,b)[None,:]).abs()<=128
        parts.append(F.scaled_dot_product_attention(q[:,:,start:end],k[:,:,a:b],v[:,:,a:b],attn_mask=mask))
    if total>n:parts.append(F.scaled_dot_product_attention(q[:,:,n:total],k[:,:,:total],v[:,:,:total]))
    return torch.cat(parts,dim=2)
enc._flex_attn=banded
from d2v_main.config import load_config
from d2v_main.attributes import ChannelSpec

def main():
    p=argparse.ArgumentParser();p.add_argument('--ckpt',required=True);p.add_argument('--run',required=True);p.add_argument('--cap',type=int,choices=[60,210],required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    run=Path(a.run);man=pd.read_parquet(run/f'manifest_{a.cap}.parquet').sort_values(['beatmap_id','segment_idx']);changed=json.loads((run/f'changed_{a.cap}.json').read_text()); ids=changed[a.shard::a.shards]
    refman=pd.read_parquet(ROOT/'data/processed/full_chart_segments.parquet').sort_values(['beatmap_id','segment_idx'])
    if a.smoke:
        # A multi-segment changed chart, an odd boundary, and an unchanged chart.
        gc=man[man.beatmap_id.isin(changed)].groupby('beatmap_id'); sizes=gc.size(); first=int(sizes[sizes>1].index[0]); odd=man[(man.beatmap_id.isin(changed)) & (man.end_frame%2==1)]; second=int(odd.beatmap_id.iloc[0]); unchanged=next(int(x) for x in sorted(man.beatmap_id.unique()) if int(x) not in set(changed));ids=sorted(set([first,second,unchanged]))
    man=man[man.beatmap_id.isin(ids)].reset_index(drop=True); out=run/(f'cpu_smoke_{a.cap}' if a.smoke else f'cap_{a.cap}/patch');out.mkdir(parents=True,exist_ok=True)
    cfg=load_config(ROOT/'data2vec_main/configs/audio_style_a20.yaml');spec=ChannelSpec.from_config(cfg);ck=torch.load(a.ckpt,map_location='cpu',weights_only=False);assert ck['args']['arm']=='s512l'
    model=FullChartModel(**ARMS['s512l'],dropout=float(ck['args'].get('dropout',.1)),in_channels=spec.n_channels,max_frames=23000,window=128);model.load_state_dict(ck['model']);model.eval()
    ds=EmbDataset(man,spec,int(cfg['data']['frame_hz']),float(cfg['data']['gaussian_sigma_ms']));loader=DataLoader(ds,batch_size=1,num_workers=4,collate_fn=collate,pin_memory=True)
    current=None;hs=[];ps=[];split=None;nseg=0;ws=ms=gs=None;mass=ntok=0;done=0;t=time.time()
    original=ROOT/'results/long_chart_uncapped_20261204/split_tokens'; refdir=ROOT/'results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/post_v2/emb'
    def norm(z):return z/max(float(np.linalg.norm(z)),1e-9)
    def save():
        if current is None:return
        h=np.concatenate(hs);p=np.concatenate(ps);z=norm(ws/max(mass,1e-9));zm=norm(ms/max(ntok,1e-9));zg=norm(gs/nseg)
        np.savez_compressed(out/f'chart_{current}.npz',id=np.int64(current),split=split,z=z,zmean=zm,zg=zg,mass=np.float32(mass),ntok=np.int64(ntok),n_segments=np.int16(nseg),positive_h=h,positive_p=p)
        if a.smoke:
            ref=np.load(original/f'chart_{current}.npz'); expected=float(ref['positive_p'].sum()); assert abs(mass-expected)<1e-4,(current,mass,expected)
            # States and masses from every segment, including the splice, are kept in chart order.
            check=norm((h.astype(np.float32)*p[:,None]).sum(0));cos=float(check@z);assert cos>0.9999,(current,cos)
            if current not in set(changed):
                emb=np.load(refdir/f'emb_{split}.npz');j=np.flatnonzero(emb['ids']==current);assert len(j)==1; vcos=float(z@emb['z'][j[0]]);assert vcos>0.9999,(current,vcos); gcos=float(zg@emb['zg'][j[0]]); assert gcos>0.999,(current,gcos);print('GLOBAL',current,'cos',gcos,flush=True)
            else:vcos=None
            print('SMOKE',current,'segments',nseg,'mass',mass,'ref_mass',expected,'fp16_pool_cos',cos,'v2_cos',vcos,flush=True)
    for batch in loader:
        global NCHART
        NCHART=int(batch['valid'][0])
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):h,g,_=model.forward_student(batch['x'],batch['valid'])
        h=h.float();g=g.float();p=batch['p'];v=batch['valid'];validmask=torch.arange(h.shape[1],device='cpu')[None,:]<v[:,None]
        wsum=(h*p.unsqueeze(-1)).sum(1).cpu().numpy(); msum=(h*validmask.unsqueeze(-1)).sum(1).cpu().numpy();gv=g.mean(1).cpu().numpy(); h=h.cpu().numpy();p=p.cpu().numpy()
        for j,b in enumerate(batch['bid']):
            if current!=b:
                save();done+=current is not None;current=b;hs=[];ps=[];split=batch['split'][j];nseg=0;ws=np.zeros(h.shape[-1],np.float32);ms=np.zeros_like(ws);gs=np.zeros_like(ws);mass=0.;ntok=0
            valid=int(batch['valid'][j]); mask=p[j,:valid]>0;hs.append(h[j,:valid][mask].astype(np.float16));ps.append(p[j,:valid][mask]);ws+=wsum[j];ms+=msum[j];gs+=gv[j];mass+=max(float(p[j,:valid].sum()),1e-9);ntok+=valid;nseg+=1
        if done and done%200==0:print(f'charts={done}/{len(ids)} elapsed={time.time()-t:.1f}',flush=True)
    save();(out/f'done_{a.shard}.json').write_text(json.dumps({'charts':len(ids),'ids':list(map(int,ids)),'elapsed':time.time()-t,'cap':a.cap,'step':ck.get('step')},indent=2));print(f'DONE cap={a.cap} shard={a.shard} charts={len(ids)} seconds={time.time()-t:.1f}',flush=True)
if __name__=='__main__':main()
