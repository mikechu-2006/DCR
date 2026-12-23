"""Post-hoc checks of A2-160 on the validation split and native model fit on train."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_backbone_eval as b, cnn_sv35_length as lengths
from scripts.master_table_fixed180 import pairs, weights

e, p4 = b.e, b.p4


def folder(a, stage):
    root = b.old.ROOT if a == "H60" else b.bb.ROOT/a
    return root/("Old90" if stage == 90 else "V")/str(b.SEED)


def native_train():
    rows = p4.load_records("train")
    ids = sorted(rows.beatmap_id.unique())
    pos = {k:i for i,k in enumerate(ids)}
    models = {}
    for a in b.ARMS:
        for stage in (50,90):
            f = folder(a, stage)
            models[f"{a}.{stage}"] = (*e.audit.predictions(f, ids, "train"), e.read(f/"result.json")["link"])
    num = mass = 0
    sums = {name:np.zeros(2) for name in models}
    for _,sub in rows.groupby(pd.factorize(rows.player_id)[0]//1200):
        if not sub.player_id.duplicated().any():
            continue
        p = pairs(sub, pos)
        w = weights("record", p["pn"], p["n_players"])
        num += len(w)
        mass += w.sum()
        for name,(d,u,link) in models.items():
            m = e.audit.metrics("V",d,u,link,p["ia"],p["ib"],p["y"],w)
            sums[name] += w.sum()*np.array([m["nll"],m["acc"]])
    baseline = e.read(e.OUT/"native_train.json")
    if num != baseline["pairs"]:
        raise ValueError(num)
    scores = {k:dict(nll=v[0]/mass,acc=v[1]/mass) for k,v in sums.items()}
    for s in (50,90):
        np.testing.assert_allclose(scores[f"H60.{s}"]["nll"],baseline["models"][f"Old{s}{b.SEED}"]["nll"])
    return scores


def breakdown(dan):
    ds = p4.evaluation("val",dan=dan)
    f = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    hit = (f[ds.ia] == 623951) | (f[ds.ib] == 623951)
    frames = pd.read_csv(folder("H60",90)/"val_scores.csv").set_index("beatmap_id").loc[ds.ids].n_frames.to_numpy()
    groups = lengths.duration_masks(ds, frames)
    groups = {k:groups[k] for k in lengths.CELLS}
    groups.update(kai=hit, others=~hit)
    pred = {a:np.stack(e.audit.predictions(folder(a,90), ds.ids,"val")) for a in ("H60","A2-160")}
    values,_,_ = e.budget.validate(ds, f, pred)
    contrasts = [("A2-160."+m,"H60."+m) for m in ("sat","acc")]
    out = {}
    for label,mask in groups.items():
        if not mask.any():
            continue
        r = e.ev.paired(ds,f,mask,values,contrasts,b.DRAWS)
        out[label] = r
        print(dan,label,r["pairs"],round(r["share"],4),*[tuple(round(z,6) for z in (x["delta"],*x["account95"])) for x in r["contrasts"].values()],flush=True)
    return out


if __name__ == "__main__":
    path = b.bb.ROOT/"validation.json"
    archive = e.read(path)
    for name, hashinfo in archive["checkpoints"].items():
        f = p4.ROOT/name
        if e.sha(f/"result.json") != hashinfo["metadata"] or not b.old.job.check(f,e.read(f/"config.json")):
            raise ValueError(f)
    scores = native_train()
    print(scores,flush=True)
    e.ev.write(b.bb.ROOT/"diagnostics.json",dict(reference=e.sha(path),script=e.sha(__file__),
             train=scores,full=breakdown(False),dan=breakdown(True)))
