
import json, numpy as np, pandas as pd, sys
sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
M="results/s512l_attention_radius_20261205/matrix_ep05/l128/ep05"
print(json.dumps(json.load(open(M+"/A/metrics.json")), indent=1)[:800])
d=pd.read_parquet(M+"/A/scores_val.parquet")
print(d.shape, d.head())
print("val score stats", d["x"].mean(), d["x"].std())
dt=pd.read_parquet(M+"/A/scores_test.parquet")
print("test stats", dt["x"].mean(), dt["x"].std())
from fit_core_readout import fit_beta, pair_arrays, metrics
split=pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet"); split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
ids=np.array(sorted(int(x) for x in d.beatmap_id)); cmap={int(b):i for i,b in enumerate(ids)}
sub=split[(split.split=="val")&split.beatmap_id.isin(cmap)].reset_index(drop=True)
ia,ib,y,w,pp=pair_arrays(sub,cmap,0,0)
x=d.set_index("beatmap_id")["x"].reindex(ids).values
beta,_=fit_beta(x,ia,ib,y,w)
print("recomputed beta", beta, "record", metrics(x,ia,ib,y,w,pp,beta)["record"])
