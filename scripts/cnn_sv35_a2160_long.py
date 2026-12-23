"""Fixed trained links, full training versus validation, by number of long charts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_a2160_seeds as study
from scripts.master_table_fixed180 import pairs, weights

e=study.e
ref=e.read(study.REF)
train=e.read(study.OUT/"train.json")
assert train["reference"]==e.sha(study.REF)


def evaluate(part):
    rows=e.p4.load_records(part)
    ids=sorted(rows.beatmap_id.unique())
    pos={k:i for i,k in enumerate(ids)}
    names=study.NAMES
    raw={f"{n}.{s}":study.load(n,s,ids,part,ref) for n in names for s in (50,90)}
    frames=pd.read_csv(study.folder("A1",90)/(part+"_scores.csv")).set_index("beatmap_id").loc[ids].n_frames.to_numpy()
    long=(frames>24000).astype(int)
    mass=np.zeros(3)
    totals={k:np.zeros(3) for k in raw}
    for _,sub in rows.groupby(pd.factorize(rows.player_id)[0]//1200):
        if not sub.player_id.duplicated().any():
            continue
        p=pairs(sub,pos)
        w=weights("record",p["pn"],p["n_players"])
        groups=long[p["ia"]]+long[p["ib"]]
        mass+=np.bincount(groups,weights=w,minlength=3)
        for k,(d,u,link) in raw.items():
            diff=e.ev.ha.du.pair_logits(d,u,p["ia"],p["ib"])
            z=e.ev.native_logits("V",diff,link)
            totals[k]+=np.bincount(groups,weights=w*(np.logaddexp(0,z)-p["y"]*z),minlength=3)
    out=dict(groups=(mass/mass.sum()).tolist(),scores={})
    for k,t in totals.items():
        if part=="train":
            np.testing.assert_allclose(t.sum()/mass.sum(),train["metrics"][k]["nll"])
        out["scores"][k]=(t/mass).tolist()
    if part=="train":
        plan_mass=[]
        for seed in range(3):
            m=np.zeros(3)
            for label in [str(seed),"Old90"+str(seed)]:
                for charts,a,b,_,w in study.old.exp.schedule.unpack(study.old.PLAN/(label+".npz")):
                    ll=long[[pos[i] for i in charts]]
                    m+=np.bincount(ll[a]+ll[b],weights=w,minlength=3)
            plan_mass.append((m/m.sum()).tolist())
        out["drawn"]=plan_mass
    print(part,out,flush=True)
    return out


if __name__=="__main__":
    e.ev.write(study.OUT/"long.json",{part:evaluate(part) for part in ("val","train")})
