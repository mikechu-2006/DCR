#!/usr/bin/env python3
"""Audit cap cache coverage and original chart judgement-mass conservation."""
import argparse,json,time
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--ref',required=True);p.add_argument('--cap',type=int,required=True);a=p.parse_args()
run=Path(a.run);ref=Path(a.ref);want=set(json.loads((run/f'changed_{a.cap}.json').read_text()));directory=run/f'cap_{a.cap}/patch';actual={int(f.stem.split('_')[1]) for f in directory.glob('chart_*.npz')};assert actual==want,{'missing':len(want-actual),'extra':len(actual-want)}
man=pd.read_parquet(run/f'manifest_{a.cap}.parquet');meta=man.groupby('beatmap_id').agg(nseg=('segment_idx','size'),ntok=('n_tokens','sum'));t=time.time();errors=[];total=0
for i,bid in enumerate(sorted(want)):
    with np.load(directory/f'chart_{bid}.npz') as z, np.load(ref/f'chart_{bid}.npz') as old:
        mass=float(z['mass']);pnew=float(z['positive_p'].sum());pold=float(old['positive_p'].sum());n=int(z['n_segments']);ntok=int(z['ntok'])
        if abs(mass-pold)>1e-4 or abs(pnew-pold)>1e-4 or n!=int(meta.loc[bid,'nseg']) or ntok!=int(meta.loc[bid,'ntok']) or any(not np.isfinite(z[k]).all() for k in ['z','zmean','zg']):errors.append({'id':bid,'mass':mass,'positive_mass':pnew,'original_mass':pold,'segments':n,'tokens':ntok})
        total+=pold
    if (i+1)%1000==0:print('audited',i+1,'/',len(want),'elapsed',round(time.time()-t,1),flush=True)
result={'cap':a.cap,'expected':len(want),'actual':len(actual),'missing':len(want-actual),'extra':len(actual-want),'mass_errors':errors,'total_judgement_mass':total,'elapsed':time.time()-t}
(run/f'audit_{a.cap}.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);assert not errors
