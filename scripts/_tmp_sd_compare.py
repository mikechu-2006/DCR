import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, "/data/disk2/home/wchu663/DCR")
sys.path.insert(0, "/data/disk2/home/wchu663/DCR/scripts")
from fit_core_readout import fit_beta, pair_arrays
ROOT="/data/disk2/home/wchu663/DCR"
split=pd.read_parquet(ROOT+"/data/processed/step1_h4c_fixed180_a995_split.parquet")
split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
EMB={"l128/ep05":ROOT+"/results/e3_e4/headvar/emb/l128/ep05",
     "l512/ep05":ROOT+"/results/e3_e4/headvar/emb/l512/ep05",
     "l512/ep08":ROOT+"/results/e3_e4/emb/l512/ep08",
     "l128/ep08":ROOT+"/results/e3_e4/headvar/emb/l128/ep08"}
IDS={}
for u,d in EMB.items():
    IDS[u]={sp: np.load(d+"/emb_%s.npz"%sp)["ids"].astype(np.int64) for sp in ("val","test")}
def pairs(ids, sp):
    cmap={int(b):i for i,b in enumerate(ids)}
    sub=split[split.split==sp]; sub=sub[sub.beatmap_id.isin(cmap)].reset_index(drop=True)
    ia,ib,y,w,pp=pair_arrays(sub,cmap,0,0)
    return {"ia":ia,"ib":ib,"y":y,"w":w,"pp":pp}
def rec(x,beta,pr):
    u=float(beta)*(x[pr["ib"]]-x[pr["ia"]]); loss=np.logaddexp(0,u)-pr["y"]*u
    return float((pr["w"]*loss).sum()/pr["w"].sum())
def load_scores(p):
    return pd.read_parquet(p).set_index("beatmap_id")["x"]
def head_records(unit_dir, unit, seeds):
    ids=IDS[unit]; pv=pairs(ids["val"],"val"); pt=pairs(ids["test"],"test")
    rows=[]
    for s in seeds:
        d=unit_dir+"/"+unit+"/B/s%02d"%s
        hv=load_scores(d+"/scores_val.parquet").reindex(ids["val"]).values
        ht=load_scores(d+"/scores_test.parquet").reindex(ids["test"]).values
        b,_=fit_beta(hv,pv["ia"],pv["ib"],pv["y"],pv["w"])
        rows.append({"seed":s,"val":rec(hv,b,pv),"test":rec(ht,b,pt),"beta":float(b),"hv":hv,"ht":ht,
                     "best_ep": json.load(open(d+"/metrics_seed.json")).get("best_ep") if __import__("os").path.exists(d+"/metrics_seed.json") else None})
    return rows,pv,pt
def summarize(name, unit_dir, unit, seeds):
    rows,pv,pt=head_records(unit_dir,unit,seeds)
    tests=np.array([r["test"] for r in rows]); vals=np.array([r["val"] for r in rows])
    ens_v=np.mean([r["hv"] for r in rows],axis=0); ens_t=np.mean([r["ht"] for r in rows],axis=0)
    b,_=fit_beta(ens_v,pv["ia"],pv["ib"],pv["y"],pv["w"])
    out={"name":name,"n":len(seeds),"per_head_test":[round(float(x),6) for x in tests],
         "per_head_val":[round(float(x),6) for x in vals],
         "mean_test":round(float(tests.mean()),6),"mean_val":round(float(vals.mean()),6),
         "sd_sample":round(float(tests.std(ddof=1)),6) if len(tests)>1 else None,
         "sd_pop":round(float(tests.std(ddof=0)),6) if len(tests)>0 else None,
         "range":round(float(tests.max()-tests.min()),6),
         "ens8_test":round(rec(ens_t,b,pt),6),"ens_beta":round(float(b),4),
         "best_ep":[r["best_ep"] for r in rows]}
    if len(seeds)>=3:
        tri=[]
        for c in itertools.combinations(range(len(seeds)),3):
            ev=np.mean([rows[i]["hv"] for i in c],axis=0); et=np.mean([rows[i]["ht"] for i in c],axis=0)
            bb,_=fit_beta(ev,pv["ia"],pv["ib"],pv["y"],pv["w"]); tri.append(rec(et,bb,pt))
        out["tri_mean"]=round(float(np.mean(tri)),6); out["tri_sd"]=round(float(np.std(tri,ddof=1)),6)
    return out
res=[]
res.append(summarize("L128 ep05 (8 heads)","%s/results/e3_e4/headvar/matrix_8h"%ROOT,"l128/ep05",list(range(8))))
for name,dirn,unit in (("L512 ep05 (8 heads)","%s/results/e3_e4/headvar/matrix_l512ep05_8h"%ROOT,"l512/ep05"),
                      ("L512 ep08 (8 heads)","%s/results/e3_e4/headvar/matrix_l512ep08_8h"%ROOT,"l512/ep08"),
                      ("L128 ep08 (8 heads)","%s/results/e3_e4/headvar/matrix_l128ep08_8h"%ROOT,"l128/ep08")):
    try: res.append(summarize(name,dirn,unit,list(range(8))))
    except Exception as e: res.append({"name":name,"error":repr(e)})
for name,unit in (("L128 ep05 (3 heads ref)","l128/ep05"),("L512 ep05 (3 heads ref)","l512/ep05")):
    try: res.append(summarize(name,"%s/results/e3_e4/headvar/matrix_ep05_ref"%ROOT,unit,[0,1,2]))
    except Exception as e: res.append({"name":name,"error":repr(e)})
print(json.dumps(res, indent=1))
json.dump(res, open(ROOT+"/results/e3_e4/headvar/sd_compare.json","w"), indent=1)