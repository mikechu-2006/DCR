"""Matched A2-160 / H60 seed diagnostics on the original onset-weighted runs only."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_depth_eval as base
from scripts.master_table_fixed180 import pairs, weights

e, old = base.e, base.old
REF = base.ref.ROOT/"validation.json"
OUT = base.bb.ROOT/"seed_diagnostics"
NAMES = [f"{a}{s}" for a in "HA" for s in range(3)]


def folder(name, stage):
    root,s=base.ARMS[name]
    return root/{10:f"B/{s}/warm",30:f"B/{s}/joint",50:f"V/{s}",90:f"Old90/{s}"}[stage]


def load(name,stage,ids,part,ref):
    path=folder(name,stage)
    row=e.read(path/"result.json")
    ptr=ref["checks"][name][(10,30,50,90).index(stage)]
    fn=part+"_scores.csv"
    if (ptr["sha"]!=row["files"]["final.pt"] or row["state"]!=ptr["state"]
            or e.sha(path/fn)!=row["files"][fn] or row["config"]["seed"]!=int(name[1])):
        raise ValueError(path)
    return (*e.audit.predictions(path, ids, part),row["link"])


def training(ref):
    rows=e.p4.load_records("train")
    ids=sorted(rows.beatmap_id.unique())
    pos={i:j for j,i in enumerate(ids)}
    raw={f"{name}.{stage}":load(name,stage,ids,"train",ref) for stage in (50,90) for name in NAMES}
    totals={k:np.zeros(2) for k in raw}
    mass=count=0
    for _,sub in rows.groupby(pd.factorize(rows.player_id)[0]//1200):
        if not sub.player_id.duplicated().any():
            continue
        p=pairs(sub,pos)
        w=weights("record",p["pn"],p["n_players"])
        mass+=w.sum()
        count+=len(w)
        for name,(d,u,link) in raw.items():
            m=e.audit.metrics("V",d,u,link,p["ia"],p["ib"],p["y"],w)
            totals[name] += w.sum()*np.array([m["nll"],m["acc"]])
    baseline=e.read(e.OUT/"native_train.json")
    assert count==baseline["pairs"]==4920549
    out={k:dict(nll=v[0]/mass,acc=v[1]/mass,plans=[]) for k,v in totals.items()}
    meta=e.read(old.MANIFEST)
    for s in range(3):
        for stage in (50,90):
            np.testing.assert_allclose(out[f"H{s}.{stage}"]["nll"],baseline["models"][f"Old{stage}{s}"]["nll"])
        draws=[]
        for stage,fn,digest in [(50,f"{s}.npz",meta["plans"][str(s)]["sha256"]),
                (90,f"Old90{s}.npz",meta["suffix"][str(s)]["arms"]["Old90"]["sha256"])]:
            path=old.PLAN/fn
            assert e.sha(path)==digest
            draws.extend(old.exp.schedule.unpack(path))
            i,j,y,w = map(np.concatenate,zip(*[(np.array([pos[k] for k in charts])[a],
                    np.array([pos[k] for k in charts])[b],y,w) for charts,a,b,y,w in draws]))
            assert len(w)==ref["checks"][f"A{s}"][2 if stage==50 else 3]["views"]
            np.testing.assert_allclose(w.sum(dtype=np.float64),len(draws),rtol=1e-6)
            for name in NAMES:
                key=f"{name}.{stage}"
                out[key]["plans"].append(e.audit.metrics("V",*raw[key],i,j,y,w.astype(float))["nll"])
    for k,v in out.items():
        print(k,round(v["nll"],6),round(v["acc"],6),np.round(v["plans"],6),flush=True)
    return out


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    ref=e.read(REF)
    e.ev.write(OUT/"train.json",dict(reference=e.sha(REF),metrics=training(ref)))
