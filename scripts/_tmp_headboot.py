import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/data/disk2/home/wchu663/DCR"); sys.path.insert(0, "/data/disk2/home/wchu663/DCR/scripts")
from fit_core_readout import fit_beta, pair_arrays
ROOT="/data/disk2/home/wchu663/DCR"
split=pd.read_parquet(ROOT+"/data/processed/step1_h4c_fixed180_a995_split.parquet"); split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
EMB_PATHS={"l128/ep05":ROOT+"/results/e3_e4/headvar/emb/l128/ep05",
           "l512/ep05":ROOT+"/results/e3_e4/headvar/emb/l512/ep05",
           "l128/ep08":ROOT+"/results/e3_e4/headvar/emb/l128/ep08",
           "l512/ep08":ROOT+"/results/e3_e4/emb/l512/ep08"}
def ids_for(unit):
    d=EMB_PATHS[unit]
    return {sp: np.load(d+"/emb_%s.npz"%sp)["ids"].astype(np.int64) for sp in ("val","test")}
def pairs(ids,sp):
    cmap={int(b):i for i,b in enumerate(ids)}
    sub=split[split.split==sp]; sub=sub[sub.beatmap_id.isin(cmap)].reset_index(drop=True)
    ia,ib,y,w,pp=pair_arrays(sub,cmap,0,0)
    return {"ia":ia,"ib":ib,"y":y,"w":w,"pp":pp}
def rec(x,beta,pr):
    u=float(beta)*(x[pr["ib"]]-x[pr["ia"]]); loss=np.logaddexp(0,u)-pr["y"]*u
    return float((pr["w"]*loss).sum()/pr["w"].sum())
def load_scores(p): return pd.read_parquet(p).set_index("beatmap_id")["x"]
def load_heads(run, unit, seeds):
    out={}
    for s in seeds:
        d=ROOT+"/results/e3_e4/headvar/%s/%s/B/s%02d" % (run, unit, s)
        out[s]=(load_scores(d+"/scores_val.parquet"), load_scores(d+"/scores_test.parquet"))
    return out
def eval_delta(runA, unitA, runB, unitB, seeds, reps=300, seed=0):
    ids=ids_for(unitA); pv=pairs(ids["val"],"val"); pt=pairs(ids["test"],"test")
    HA=load_heads(runA,unitA,seeds); HB=load_heads(runB,unitB,seeds)
    vid=ids["val"]; tid=ids["test"]
    VA={s:HA[s][0].reindex(vid).values for s in seeds}; TA={s:HA[s][1].reindex(tid).values for s in seeds}
    VB={s:HB[s][0].reindex(vid).values for s in seeds}; TB={s:HB[s][1].reindex(tid).values for s in seeds}
    def point(idx):
        ev=np.mean([VA[s] for s in idx],axis=0); et=np.mean([TA[s] for s in idx],axis=0)
        fv=np.mean([VB[s] for s in idx],axis=0); ft=np.mean([TB[s] for s in idx],axis=0)
        bA,_=fit_beta(ev,pv["ia"],pv["ib"],pv["y"],pv["w"]); bB,_=fit_beta(fv,pv["ia"],pv["ib"],pv["y"],pv["w"])
        return rec(et,bA,pt), rec(ft,bB,pt)
    rA,rB=point(seeds)
    rng=np.random.default_rng(seed); ds=[]
    for _ in range(reps):
        pick=list(rng.integers(0,len(seeds),len(seeds)))
        a,b=point(pick); ds.append(b-a)
    ds=np.array(ds)
    return {"A_test":rA,"B_test":rB,"delta":rB-rA,
            "head_ci95":[float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))],
            "head_boot_mean":float(ds.mean()),"reps":reps}
out={}
out["ep05_l512_minus_l128"]=eval_delta("matrix_8h","l128/ep05","matrix_l512ep05_8h","l512/ep05",list(range(8)))
out["ep08_l512_minus_l128"]=eval_delta("matrix_l128ep08_8h","l128/ep08","matrix_l512ep08_8h","l512/ep08",list(range(8)))
print(json.dumps(out, indent=1))
json.dump(out, open(ROOT+"/results/e3_e4/headvar/headboot_both.json","w"), indent=1)