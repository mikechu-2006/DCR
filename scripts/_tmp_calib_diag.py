import json, numpy as np, pandas as pd
from scipy.optimize import minimize
ROOT="/data/disk2/home/wchu663/DCR"
OD=ROOT+"/results/e3_e4/pool_mlp"
split=pd.read_parquet(ROOT+"/data/processed/step1_h4c_fixed180_a995_split.parquet")
split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
def load(p):
    d=pd.read_parquet(p); return d.set_index("beatmap_id")["x"]
def pairs_for(ids, sp, seed=0):
    # replicate fit_core_readout.pair_arrays on this split table
    tab=split[split.split==sp].reset_index(drop=True)
    cmap={int(b):i for i,b in enumerate(ids)}
    tab=tab[tab.beatmap_id.isin(cmap)].reset_index(drop=True)
    import sys; sys.path.insert(0,ROOT+"/scripts")
    from fit_core_readout import pair_arrays, fit_beta
    ia,ib,y,w,pp=pair_arrays(tab,cmap,0,seed)
    return ia,ib,y,w,pp,tab
matB_val=load(ROOT+"/results/e3_e4/matrix/l512/ep08/B/ensemble/scores_val.parquet")
matB_test=load(ROOT+"/results/e3_e4/matrix/l512/ep08/B/ensemble/scores_test.parquet")
arms={}
for arm in ("pool_mlp","mlp_pool"):
    arms[arm]={"val":load(OD+"/"+arm+"/ensemble/scores_val.parquet"),
               "test":load(OD+"/"+arm+"/ensemble/scores_test.parquet")}
# ids: use intersection of val/test across arms and B
val_ids=sorted(set.intersection(*[set(x["val"].index) for x in arms.values()], set(matB_val.index)))
test_ids=sorted(set.intersection(*[set(x["test"].index) for x in arms.values()], set(matB_test.index)))
iva,ivb,ivy,ivw,ivpp,ivtab=pairs_for(val_ids,"val")
ita,itb,ity,itw,itpp,ittab=pairs_for(test_ids,"test")
from fit_core_readout import fit_beta
def beta_of(x, ia, ib, y, w): return float(fit_beta(x,ia,ib,y,w)[0])
def rec(x,beta,ia,ib,y,w):
    u=beta*(x[ib]-x[ia]); loss=np.logaddexp(0,u)-y*u
    return float((w*loss).sum()/w.sum())
def acc(x,ia,ib,y,w):
    d=x[ib]-x[ia]; pred=(d>0).astype(np.float64)
    pred=np.where(d==0,0.5,pred)
    return float((w*(pred==y)).sum()/w.sum())
out={}
for arm in ("B","pool_mlp","mlp_pool"):
    if arm=="B": xv=matB_val.reindex(val_ids).values; xt=matB_test.reindex(test_ids).values
    else: xv=arms[arm]["val"].reindex(val_ids).values; xt=arms[arm]["test"].reindex(test_ids).values
    bv=beta_of(xv,iva,ivb,ivy,ivw); bt=beta_of(xt,ita,itb,ity,itw)
    out[arm]={"beta_val":bv,"beta_test":bt,
              "val_record_own":rec(xv,bv,iva,ivb,ivy,ivw),
              "val_record_oracle":rec(xv,bt,iva,ivb,ivy,ivw),
              "test_record_valbeta":rec(xt,bv,ita,itb,ity,itw),
              "test_record_testbeta":rec(xt,bt,ita,itb,ity,itw),
              "test_acc_valbeta":acc(xt,ita,itb,ity,itw),
              "test_acc_oracle":acc(xt,ita,itb,ity,itw)}
bb=out["pool_mlp"]["beta_val"]
for arm in ("B","mlp_pool"):
    xv = matB_val.reindex(val_ids).values if arm=="B" else arms[arm]["val"].reindex(val_ids).values
    xt = matB_test.reindex(test_ids).values if arm=="B" else arms[arm]["test"].reindex(test_ids).values
    out[arm]["test_record_sharedbeta"]=rec(xt,bb,ita,itb,ity,itw)
    out[arm]["val_record_sharedbeta"]=rec(xv,bb,iva,ivb,ivy,ivw)
json.dump(out, open(OD+"/calibration_diagnostics.json","w"), indent=1)
print(json.dumps(out, indent=1))
