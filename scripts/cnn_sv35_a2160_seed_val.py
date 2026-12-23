"""Validation-only diagnostics for paired A2-160 and H60 seeds."""
from pathlib import Path
import sys
from itertools import combinations
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_a2160_seeds as study
from scripts import cnn_sv35_length as length

e=study.e
ds=e.p4.evaluation("val")
ref=e.read(study.REF)
family=e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
feat=pd.read_csv(e.OUT/"val_chart_features.csv").set_index("beatmap_id").loc[ds.ids]
np.testing.assert_array_equal(feat.family.to_numpy(),family)
kai=(family[ds.ia]==623951)|(family[ds.ib]==623951)
w=ds.weight/ds.weight.sum()
groups=dict(all=np.ones_like(kai),kai=kai,other=~kai)
for k,v in length.duration_masks(ds,np.rint(feat.seconds.to_numpy()*100)).items():
    if k in length.CELLS:
        groups[k]=v
        groups[k+"other"]=v&~kai


def summary(stage):
    scores={}
    native={}
    for n in study.NAMES:
        d,u,link=study.load(n,stage,ds.ids,"val",ref)
        scores[n]=(d,u)
        native[n]=e.audit.metrics("V",d,u,link,ds.ia,ds.ib,ds.y,ds.weight)
        if stage==90:
            scores[n+"d"]=(d,np.zeros_like(u))
    if stage==90:
        for p in "HA":
            for i,j in combinations(range(3),2):
                scores[f"{p}{i}{j}"]=np.mean([scores[f"{p}{i}"],scores[f"{p}{j}"]],axis=0)
    values,_,_=e.budget.validate(ds,family,scores)
    out=dict(native=native,groups={},spread={})
    for k,mask in groups.items():
        out["groups"][k]=dict(mass=w[mask].sum(),nll={n:np.average(values[n+".sat"][mask],weights=w[mask]) for n in scores},
                              acc={n:np.average(values[n+".acc"][mask],weights=w[mask]) for n in scores})
    for p in "HA":
        d=np.stack([scores[p+str(i)][0] for i in range(3)])
        dx=d[:,ds.ib]-d[:,ds.ia]
        dx=dx/np.sqrt(dx**2@w)[:,None]
        out["spread"][p]=dict(variance=float(w@dx.var(axis=0)),
                             disagree=float(w@(np.sign(dx).min(axis=0)!=np.sign(dx).max(axis=0))),
                             rms_by_pair=[float(np.sqrt(w@(dx[i]-dx[j])**2)) for i,j in combinations(range(3),2)],
                             d_corr=np.corrcoef(d).tolist())
        if stage>=50:
            out["spread"][p]["u_corr"]=np.corrcoef(np.stack([scores[p+str(i)][1] for i in range(3)])).tolist()
    print(stage,out["groups"]["all"]["nll"],flush=True)
    if stage==90:
        for n in study.NAMES:
            np.testing.assert_allclose(out["groups"]["all"]["nll"][n],ref["full_all"]["metrics"][n+".sat"],rtol=0,atol=1e-10)
        pairs=[(a+"."+m,b+"."+m) for a,b in (("A2","A1"),("A2","A0"),("A2","H2"),("H2","H1")) for m in ("sat","acc")]
        out["paired"]={k:e.ev.paired(ds,family,groups[k],values,pairs,2000) for k in ("all","other")}
        for a,b in (("A2","A1"),("A2","H2"),("H2","H1")):
            gap=values[a+".sat"]-values[b+".sat"]
            # Assign half the weighted loss difference to each endpoint, including within-family pairs.
            impact=(np.bincount(ds.ia,weights=w*gap,minlength=len(family))+
                    np.bincount(ds.ib,weights=w*gap,minlength=len(family)))/2
            np.testing.assert_allclose(impact.sum(),w@gap)
            df=feat.copy()
            df["contribution"]=impact
            for n in study.NAMES:
                d,u=scores[n]
                df["d_"+n]=(d-d.mean())/d.std()
                df["u_"+n]=u
            df.sort_values("contribution",ascending=False).to_csv(study.OUT/f"{a}_vs_{b}.csv")
    return out


if __name__=="__main__":
    study.OUT.mkdir(exist_ok=True)
    out={}
    for stage in (90,10,30,50):
        out[str(stage)]=summary(stage)
        e.ev.write(study.OUT/f"val{stage}.json",out[str(stage)])
