#!/usr/bin/env python3
"""Build cap variants from v2 retained intervals, preserving its rounding."""
import argparse, math, json, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'data2vec_main')]
from dcr.full_chart_data import equal_segments
p=argparse.ArgumentParser();p.add_argument('--original',default=str(ROOT/'data/processed/full_chart_segments.parquet'));p.add_argument('--out',required=True);a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);old=pd.read_parquet(a.original).sort_values(['beatmap_id','segment_idx']); groups=list(old.groupby('beatmap_id',sort=True)); report={}
for cap in (210,60):
    rows=[]; changed=[]
    for bid,g in groups:
        first=g.iloc[0]; start=int(g.start_frame.min());end=int(g.end_frame.max()); assert len(g.split.unique())==1 and len(g.pretrain_split.unique())==1
        segs=equal_segments(start/100.0,end/100.0,max_sec=cap); bounds=[]
        for j,(s,e) in enumerate(segs):
            sf=int(round(s*100));ef=min(int(first.n_frames),max(sf+2,int(round(e*100)))); bounds.append((sf,ef))
            rows.append(dict(beatmap_id=int(bid),split=first.split,pretrain_split=first.pretrain_split,segment_idx=j,n_segments=len(segs),start_frame=sf,end_frame=ef,n_frames=int(first.n_frames),n_tokens=math.ceil((ef-sf)/2)))
        orig=list(zip(g.start_frame.astype(int),g.end_frame.astype(int)))
        assert bounds[0][0]==start and bounds[-1][1]==end and all(x[1]==y[0] for x,y in zip(bounds,bounds[1:]))
        if bounds!=orig:changed.append(int(bid))
    pd.DataFrame(rows).to_parquet(out/f'manifest_{cap}.parquet',index=False); (out/f'changed_{cap}.json').write_text(json.dumps(changed)+'\n')
    report[str(cap)]={'charts':len(groups),'segments':len(rows),'changed':len(changed),'unchanged':len(groups)-len(changed)}
(out/'manifest_summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
