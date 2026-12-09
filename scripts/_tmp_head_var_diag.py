
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from fit_core_readout import fit_beta, metrics, pair_arrays
import eval_radius_depth as E

M="results/s512l_attention_radius_20261205/matrix_ep05"
split=pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet")
split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
def load(p):
    d=pd.read_parquet(p); return d.set_index("beatmap_id")["x"]
def pairs(ids, sp):
    return E.build_pairs(split, sp, ids, 0, sp)
unit=M+"/l128/ep05"
A=load(unit+"/A/scores_val.parquet"); At=load(unit+"/A/scores_test.parquet")
val_ids=sorted(int(x) for x in A.index)
test_ids=sorted(int(x) for x in At.index)
pv=pairs(val_ids,"val"); pt=pairs(test_ids,"test")
def obj(x,beta,pr):
    u=beta*(x[pr["ib"]]-x[pr["ia"]]); loss=np.logaddexp(0,u)-pr["y"]*u
    return float((pr["w"]*loss).sum()/pr["w"].sum())
heads={}
for k in (0,1,2):
    hv=load(unit+f"/B/s0{k}/scores_val.parquet").reindex(val_ids).values
    ht=load(unit+f"/B/s0{k}/scores_test.parquet").reindex(test_ids).values
    bv,_=fit_beta(hv,pv["ia"],pv["ib"],pv["y"],pv["w"])
    bt,_=fit_beta(ht,pt["ia"],pt["ib"],pt["y"],pt["w"])
    heads[k]=dict(hv=hv,ht=ht,bv=float(bv),bt=float(bt),
                  val=obj(hv,bv,pv),test_valb=obj(ht,bv,pt),test_testb=obj(ht,bt,pt))
    print("head%d val %.6f beta_val %.4f | test(valb) %.6f | test(testb) %.6f beta_test %.4f" % (
        k, heads[k]["val"], bv, heads[k]["test_valb"], heads[k]["test_testb"], bt))
# A reference
av,bav=fit_beta(A.reindex(val_ids).values,pv["ia"],pv["ib"],pv["y"],pv["w"])
print("A: val %.6f test %.6f beta %.4f" % (obj(A.reindex(val_ids).values,bav,pv), obj(At.reindex(test_ids).values,bav,pt), bav))
# 3-head equal ensemble
ens_v=np.mean([heads[k]["hv"] for k in heads],axis=0); ens_t=np.mean([heads[k]["ht"] for k in heads],axis=0)
be,_=fit_beta(ens_v,pv["ia"],pv["ib"],pv["y"],pv["w"])
print("ens3: val %.6f test %.6f beta %.4f" % (obj(ens_v,be,pv), obj(ens_t,be,pt), be))
# rank correlations between heads on test scores
from scipy.stats import spearmanr, pearsonr
ts=[heads[k]["ht"] for k in heads]
for i in range(3):
    for j in range(i+1,3):
        print("test spearman head%d/head%d = %.4f pearson(stdscores) %.4f" % (
            i,j,spearmanr(ts[i],ts[j]).statistic, pearsonr(ts[i],ts[j]).statistic))
# head score spread per chart (after per-head z-score)
z=[(t-t.mean())/t.std() for t in ts]
spread=np.std(np.stack(z),axis=0)
print("per-chart spread of standardized head scores: mean %.4f p95 %.4f max %.4f" % (spread.mean(), np.percentile(spread,95), spread.max()))
# head vs A base residual: where do heads disagree most (chart length?)
man=pd.read_parquet("data/processed/full_chart_segments.parquet")
per=man.groupby("beatmap_id").agg(ntok=("n_tokens","sum"), nseg=("segment_idx","nunique"))
dur=(per.ntok/50.0).reindex(test_ids).values
diff=np.abs(z[0]-z[1])
print("corr(|head0-head1|, duration) = %.3f" % np.corrcoef(diff,dur)[0,1])
