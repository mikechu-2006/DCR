
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from fit_core_readout import fit_beta, pair_arrays

ROOTS = {0: "results/s512l_attention_radius_20261205/matrix_ep05",
         1: "archive/transfer/e1a_matrix/s1",
         2: "archive/transfer/e1a_matrix/s2"}
SPLITS=("val","test")
split_df=pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet")
split_df["beatmap_id"]=split_df["beatmap_id"].astype(np.int64)

def load(p):
    d=pd.read_parquet(p); return d.set_index("beatmap_id")["x"]

def build_pairs(ids, sp):
    cmap={int(b):i for i,b in enumerate(ids)}
    sub=split_df[split_df.split==sp]; sub=sub[sub.beatmap_id.isin(cmap)].reset_index(drop=True)
    ia,ib,y,w,pp=pair_arrays(sub,cmap,0,0)
    groups=[g for _,g in sub.groupby("player_id",sort=False)]
    base=[int(g["player_id_base"].iloc[0]) for g in groups]
    uniq={b:i for i,b in enumerate(sorted(set(base)))}
    cl=np.asarray([uniq[b] for b in base],np.int64)[pp]
    return dict(ia=ia,ib=ib,y=y,w=w,cl=cl,n_cl=int(len(uniq)),n_pairs=int(len(y)),ids=ids)

# canonical ids from seed0 l128 B ensemble
ids=np.asarray(sorted(int(x) for x in load(ROOTS[0]+"/l128/ep05/B/ensemble/scores_val.parquet").index),np.int64)
vals={}
test_ids=np.asarray(sorted(int(x) for x in load(ROOTS[0]+"/l128/ep05/B/ensemble/scores_test.parquet").index),np.int64)
pairs={"val":build_pairs(ids,"val"),"test":build_pairs(test_ids,"test")}
print("pairs", pairs["val"]["n_pairs"], pairs["test"]["n_pairs"])

def record(x,beta,pr):
    u=float(beta)*(x[pr["ib"]]-x[pr["ia"]]); loss=np.logaddexp(0,u)-pr["y"]*u
    return float((pr["w"]*loss).sum()/pr["w"].sum())
def beta_of(x,pr): return float(fit_beta(x,pr["ia"],pr["ib"],pr["y"],pr["w"])[0])
def sums(x,beta,pr):
    u=float(beta)*(x[pr["ib"]]-x[pr["ia"]]); loss=np.logaddexp(0,u)-pr["y"]*u
    return np.bincount(pr["cl"],weights=pr["w"]*loss,minlength=pr["n_cl"]), np.bincount(pr["cl"],weights=pr["w"],minlength=pr["n_cl"])
def rec_sums(s,c): return float((c@s[0])/max(1e-12,c@s[1]))

units={}
for seed,root in ROOTS.items():
    for r in ("l128","l512"):
        d=root+"/"+r+"/ep05"
        entry={}
        for arm in ("B","BD3z","BD3"):
            ens={}
            ok=True
            for sp in SPLITS:
                p=d+"/"+arm+"/ensemble/scores_"+sp+".parquet"
                try: ens[sp]=load(p).reindex(ids if sp=="val" else test_ids).to_numpy(np.float64)
                except FileNotFoundError: ok=False
            if not ok: continue
            bv=beta_of(ens["val"],pairs["val"])
            entry[arm]={"val":record(ens["val"],bv,pairs["val"]),
                        "test":record(ens["test"],bv,pairs["test"]),"beta":bv,
                        "sums":sums(ens["test"],bv,pairs["test"])}
            heads=[]
            for h in ("s00","s01","s02"):
                try:
                    hv=load(d+"/"+arm+"/"+h+"/scores_val.parquet").reindex(ids).to_numpy(np.float64)
                    ht=load(d+"/"+arm+"/"+h+"/scores_test.parquet").reindex(test_ids).to_numpy(np.float64)
                except FileNotFoundError: continue
                bh=beta_of(hv,pairs["val"]); heads.append(record(ht,bh,pairs["test"]))
            entry[arm]["heads"]=heads
        units[(seed,r)]=entry

rng=np.random.default_rng(0); n_cl=pairs["test"]["n_cl"]; reps=2000
counts=[np.bincount(rng.integers(0,n_cl,n_cl),minlength=n_cl).astype(np.float64) for _ in range(reps)]

def delta_ci(sA,sB):
    pts=[rec_sums(sB,c)-rec_sums(sA,c) for c in counts]
    v=np.asarray(pts)
    return {"point": float(rec_sums(sB,np.ones(n_cl))-rec_sums(sA,np.ones(n_cl))),
            "ci95":[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]}

out={}
for (seed,r),e in units.items():
    key="s%d/%s"%(seed,r)
    out[key]={}
    for arm in e:
        out[key][arm]={"val":round(e[arm]["val"],6),"test":round(e[arm]["test"],6),
                       "beta":round(e[arm]["beta"],4),"heads":[round(x,6) for x in e[arm]["heads"]],
                       "head_sd":round(float(np.std(e[arm]["heads"],ddof=1)),6) if len(e[arm]["heads"])>1 else None}
    if "BD3z" in e and "B" in e:
        out[key]["BD3z_minus_B"]=delta_ci(e["B"]["sums"],e["BD3z"]["sums"])
    if "BD3" in e and "B" in e:
        out[key]["BD3_minus_B"]=delta_ci(e["B"]["sums"],e["BD3"]["sums"])

# L512-L128 per seed for B and BD3z
for seed in (0,1,2):
    for arm in ("B","BD3z","BD3"):
        if (seed,"l512") in units and (seed,"l128") in units:
            a=units[(seed,"l128")].get(arm); b=units[(seed,"l512")].get(arm)
            if a and b:
                out["s%d/l512_minus_l128/%s"%(seed,arm)]=delta_ci(a["sums"],b["sums"])

# cross-seed mean of L512-L128
for arm in ("B","BD3z"):
    ds=[]
    for seed in (0,1,2):
        a=units[(seed,"l128")].get(arm); b=units[(seed,"l512")].get(arm)
        if a and b:
            ds.append([rec_sums(b["sums"],c)-rec_sums(a["sums"],c) for c in counts])
    if ds:
        v=np.mean(np.asarray(ds),axis=0)
        out["cross_seed_mean/l512_minus_l128/"+arm]={
            "point": float(np.mean([rec_sums(units[(s,"l512")][arm]["sums"],np.ones(n_cl))
                                    -rec_sums(units[(s,"l128")][arm]["sums"],np.ones(n_cl)) for s in (0,1,2)])),
            "ci95":[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))],
            "per_seed":[out["s%d/l512_minus_l128/%s"%(s,arm)]["point"] for s in (0,1,2)]}

json.dump(out, open("results/e3_e4/bd3z_report.json","w"), indent=1)

print("== BD3z / BD3 / B test records (seed/radius)")
for k in sorted(out):
    if "/" in k and k.count("/")==1:
        e=out[k]; print(k, {a:(e[a]["test"],e[a]["head_sd"]) for a in e})
print("== BD3z - B")
for k in sorted(out):
    if k.endswith("BD3z_minus_B"):
        print(k, "%+.6f [%+.6f, %+.6f]"%(out[k]["point"],out[k]["ci95"][0],out[k]["ci95"][1]))
print("== BD3 - B")
for k in sorted(out):
    if k.endswith("BD3_minus_B"):
        print(k, "%+.6f [%+.6f, %+.6f]"%(out[k]["point"],out[k]["ci95"][0],out[k]["ci95"][1]))
print("== L512-L128 per arm")
for k in sorted(out):
    if "l512_minus_l128" in k:
        print(k, "%+.6f [%+.6f, %+.6f]"%(out[k]["point"],out[k]["ci95"][0],out[k]["ci95"][1]))