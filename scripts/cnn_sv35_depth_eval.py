"""Validation-only screen. Separate matched A2 seeds from equal head/tail models."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_eval as e, cnn_sv35_position_train as pos
from scripts.master_table_fixed180 import player_spearman

ref, bb, old = pos.ref, pos.bb, pos.old
ARMS = {**{a:(ref.ROOT/a,1) for a in ref.ARMS},**{a:(pos.ROOT/a,1) for a in pos.ARMS},
        **{f"H{s}":(old.ROOT,s) for s in range(3)}, **{f"A{s}":(bb.ROOT/"A2-160",s) for s in range(3)}}
PAIRS = [("D1","D0"),("D2","D0"),("D2","D1"),("D3","D2"),("D3","D0"),
         ("Post160","Pre160"),("Pre160","D0"),("Post160","D0"),
         ("A0","H0"),("A1","H1"),("A2","H2"),("Amean","Hmean"),("Aens","Hens")]


def check(arm,ds):
    root,s = ARMS[arm]
    stats = e.read(bb.exp.base.moments.STATS)
    report = []
    extra = {}
    if arm in ref.ARMS:
        extra = ref.metadata(arm)
    elif arm in pos.ARMS:
        extra = pos.metadata(arm)
    elif arm.startswith("A"):
        code = Path(bb.__file__).read_bytes().replace(b"SEED = 1",f"SEED = {s}".encode())
        extra = dict(backbone="A2-160",backbone_source=hashlib.sha256(code).hexdigest())
    previous = None
    for part in (f"B/{s}/warm",f"B/{s}/joint",f"V/{s}",f"Old90/{s}"):
        path = root/part
        cfg = e.read(path/"config.json")
        row = e.read(path/"result.json")
        template = e.read(old.ROOT/part/"config.json")
        if not old.job.check(path,cfg):
            raise ValueError(path)
        for k,v in {**template,**extra}.items():
            if k not in ("initial","parent","parent_state","parameters") and cfg[k]!=v:
                raise ValueError((path,k))
        if arm in ref.ARMS:
            n,split = ref.ARMS[arm]
            net = ref.depth.build(cfg["arm"],s,stats,extra=n,parallel=split)
        elif arm in pos.ARMS:
            net = pos.build(cfg["arm"],s,stats,position=arm)
        elif arm.startswith("A"):
            net = bb.model(cfg["arm"],s,stats,arch="A2-160")
        else:
            net = bb.NoSV(cfg["arm"],s,stats)
        bb.exp.attach(net,"B")
        if previous is not None:
            if (cfg["parent"],cfg["parent_state"]) != (report[-1]["sha"],report[-1]["state"]):
                raise ValueError(path)
            if cfg["target"]==90:
                bb.exp.attach(net,"U")
            missing,other = net.load_state_dict(previous,strict=False)
            expected = {"attention."+k for k in net.attention.state_dict()} if cfg["target"]==30 else set()
            if set(missing)!=expected or other:
                raise ValueError(path)
            if cfg["target"]==50:
                bb.exp.attach(net,"U")
        if old.job.rf.old.state_digest(net)!=cfg["initial"] or sum(p.numel() for p in net.parameters())!=cfg["parameters"]:
            raise ValueError(("initial",path))
        ck = torch.load(path/"final.pt",weights_only=True,map_location="cpu")
        previous = ck["model"]
        net.load_state_dict(previous)
        if ck["config"]!=cfg or old.job.rf.old.state_digest(net)!=row["state"] or net.link.tolist()!=row["link"]:
            raise ValueError(path)
        report.append(dict(sha=row["files"]["final.pt"],state=row["state"],seconds=row["seconds"],
                           views=cfg["total_views"],initial=cfg["initial"]))
    return np.stack(e.audit.predictions(path,ds.ids,"val")),report


def main():
    ds=e.p4.evaluation("val")
    family=e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    scores,checks={},{}
    for arm in ARMS:
        scores[arm],checks[arm]=check(arm,ds)
    assert checks["D1"][0]["initial"]==checks["D2"][0]["initial"]
    print("Verified",sum(map(len,checks.values())),"checkpoints",flush=True)
    for p in ("H","A"):
        scores[p+"ens"]=np.mean([scores[p+str(s)] for s in range(3)],axis=0)
    out=dict(checks=checks,script=e.sha(__file__),protocol=e.p4.PROTOCOL)
    baseline=e.read(e.OUT/"val_fit.json")["modes"]
    for mode in ("dan","full"):
        data=e.p4.evaluation("val",dan=True) if mode=="dan" else ds
        np.testing.assert_array_equal(data.ids,ds.ids)
        fields,params,_=e.budget.validate(data,family,scores)
        comparisons=[]
        for m in ("sat","acc"):
            for p in ("A","H"):
                fields[p+"mean."+m]=np.mean([fields[p+str(s)+"."+m] for s in range(3)],axis=0)
            comparisons.extend((a+"."+m,b+"."+m) for a,b in PAIRS)
        kai=(family[data.ia]==623951)|(family[data.ib]==623951)
        masks={"all":np.ones(len(data.y),bool),"other":~kai}
        if mode=="dan":
            masks["near"]=e.target.near_threshold(data)
        for name,mask in masks.items():
            result=e.ev.paired(data,family,mask,fields,comparisons,2000)
            out[mode+"_"+name]=result
            print(mode,name,{k:round(v,6) for k,v in result["metrics"].items() if k.endswith(".sat")},flush=True)
        for num in ("0","1","2","ensemble"):
            for m in ("sat","acc"):
                np.testing.assert_allclose(out[mode+"_all"]["metrics"]["H"+num[:3]+"."+m],
                    baseline[mode]["members"][num]["means"]["Old90."+m],rtol=0,atol=1e-10)
        out[mode+"_params"]=params
    out["spearman"]={k:float(player_spearman(d,ds.rows,ds.pos)[0]) for k,(d,u) in scores.items()}
    e.ev.write(ref.ROOT/"validation.json",out)


if __name__=="__main__":
    main()
