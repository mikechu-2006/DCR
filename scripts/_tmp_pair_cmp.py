
import numpy as np, pandas as pd, sys
sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
import eval_radius_depth as E
from fit_core_readout import pair_arrays, fit_beta, metrics
M="results/s512l_attention_radius_20261205/matrix_ep05/l128/ep05"
split=pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet"); split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
d=pd.read_parquet(M+"/A/scores_val.parquet")
ids=np.asarray(sorted(int(x) for x in d.beatmap_id), np.int64)
p1=E.build_pairs(split,"val",ids,0,"x")
cmap={int(b):i for i,b in enumerate(ids)}
sub=split[(split.split=="val")&split.beatmap_id.isin(cmap)].reset_index(drop=True)
ia,ib,y,w,pp=pair_arrays(sub,cmap,0,0)
print("pairs equal:", np.array_equal(p1["ia"],ia), np.array_equal(p1["ib"],ib), np.array_equal(p1["y"],y), np.array_equal(p1["w"],w))
print("n", len(ia), len(p1["ia"]))
x=d.set_index("beatmap_id")["x"].reindex(ids).values
for name, (i1,i2,yy,ww) in (("E",(p1["ia"],p1["ib"],p1["y"],p1["w"])),("manual",(ia,ib,y,w))):
    b,_=fit_beta(x,i1,i2,yy,ww)
    print(name, "beta", b, "val", metrics(x,i1,i2,yy,ww,pp,b)["record"])
