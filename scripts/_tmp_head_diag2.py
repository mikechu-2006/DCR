
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from fit_core_readout import fit_beta, metrics, pair_arrays
from scipy.stats import spearmanr

M="results/s512l_attention_radius_20261205/matrix_ep05"
split=pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet")
split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
def load(p):
    d=pd.read_parquet(p); return d.set_index("beatmap_id")["x"]
def pairs(ids, sp):
    cmap={int(b):i for i,b in enumerate(ids)}
    sub=split[split.split==sp]
    sub=sub[sub.beatmap_id.isin(cmap)].reset_index(drop=True)
    ia,ib,y,w,pp=pair_arrays(sub,cmap,0,0)
    return dict(ia=ia,ib=ib,y=y,w=w,pp=pp)
def rec(x,beta,pr):
    u=beta*(x[pr["ib"]]-x[pr["ia"]]); loss=np.logaddexp(0,u)-pr["y"]*u
    return float((pr["w"]*loss).sum()/pr["w"].sum())
unit=M+"/l128/ep05"
A=load(unit+"/A/scores_val.parquet"); At=load(unit+"/A/scores_test.parquet")
val_ids=np.asarray(sorted(int(x) for x in A.index), np.int64)
test_ids=np.asarray(sorted(int(x) for x in At.index), np.int64)
pv=pairs(val_ids,"val"); pt=pairs(test_ids,"test")
xv=A.reindex(val_ids).values; xt=At.reindex(test_ids).values
bav,_=fit_beta(xv,pv["ia"],pv["ib"],pv["y"],pv["w"])
print("A val %.6f test %.6f beta %.4f" % (rec(xv,bav,pv), rec(xt,bav,pt), bav))
heads={}
for k in (0,1,2):
    hv=load(unit+f"/B/s0{k}/scores_val.parquet").reindex(val_ids).values
    ht=load(unit+f"/B/s0{k}/scores_test.parquet").reindex(test_ids).values
    bv,_=fit_beta(hv,pv["ia"],pv["ib"],pv["y"],pv["w"])
    bt,_=fit_beta(ht,pt["ia"],pt["ib"],pt["y"],pt["w"])
    heads[k]=(hv,ht,bv,bt)
    print("head%d val %.6f b %.4f | test(valb) %.6f test(testb) %.6f bt %.4f" % (
        k, rec(hv,bv,pv), bv, rec(ht,bv,pt), rec(ht,bt,pt), bt))
ev=np.mean([heads[k][0] for k in heads],axis=0); et=np.mean([heads[k][1] for k in heads],axis=0)
be,_=fit_beta(ev,pv["ia"],pv["ib"],pv["y"],pv["w"])
print("ens3 val %.6f test %.6f beta %.4f" % (rec(ev,be,pv), rec(et,be,pt), be))
ts=[heads[k][1] for k in heads]
for i in range(3):
    for j in range(i+1,3):
        print("spearman head%d/head%d %.4f" % (i,j,spearmanr(ts[i],ts[j]).statistic))
z=[(t-t.mean())/t.std() for t in ts]
print("spread mean %.4f p95 %.4f" % (np.std(np.stack(z),axis=0).mean(), np.percentile(np.std(np.stack(z),axis=0),95)))
# ensemble of subsets
import itertools
for r in (1,2,3):
    vals=[]
    for c in itertools.combinations(range(3), r):
        e=np.mean([heads[k][1] for k in c],axis=0)
        b,_=fit_beta(np.mean([heads[k][0] for k in c],axis=0),pv["ia"],pv["ib"],pv["y"],pv["w"])
        vals.append(rec(e,b,pt))
    print("subset size",r,"test mean %.6f sd %.6f min %.6f max %.6f" % (np.mean(vals),np.std(vals),min(vals),max(vals)))
