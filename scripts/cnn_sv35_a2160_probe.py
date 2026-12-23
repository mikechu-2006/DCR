"""Seed-1 A2-160 vs H60, validation-only gamma cross-fit and late-stage loss accounting."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_backbone_eval as b
from scripts import cnn_sv35_nocap_val as cv

e, p4 = b.e, b.p4
arms = ("H60", "A2-160")


def read_scores(ds, name, stage):
    root = b.old.ROOT if name == "H60" else b.bb.ROOT/name
    f = root/{30:"B/1/joint", 50:"V/1", 90:"Old90/1"}[stage]
    info = e.read(f/"result.json")
    if e.sha(f/"val_scores.csv") != info["files"]["val_scores.csv"]:
        raise ValueError(f)
    return np.stack(e.audit.predictions(f, ds.ids, "val"))


def crossfit(ds, family, archive):
    near = e.target.near_threshold(ds)
    fields, fits, pairs = {}, {}, []
    for arm in arms:
        d,u = read_scores(ds,arm,90)
        x = e.ev.oriented(ds, (d,u))
        z = e.ev.oriented(ds, (u,u))
        fields[arm] = (x > 0).astype(float) == ds.y
        gammas = fits[arm] = {}
        for name, mask in (("near",near),("dan",np.ones_like(near))):
            key = arm+"."+name
            g = np.full_like(x,np.nan)

            def fit(ix):
                ix = ix[mask[ix]]
                link = e.budget.fit(ds,x,ix)
                def obj(v):
                    logits = e.budget.ha.predict(x[ix]+v*z[ix],link)["sat"]
                    return np.average(np.logaddexp(0.,logits)-ds.y[ix]*logits,
                                      weights=ds.weight[ix])+.0005*v*v
                opt = minimize_scalar(obj,method="bounded",bounds=(-3.,3.),options={"xatol":1e-8})
                if not opt.success:
                    raise ValueError(opt.message)
                return float(opt.x)

            gammas[name] = dict(global_val=fit(np.arange(len(x))),folds={})
            for fold,tr,held in cv.family_folds(ds,family):
                g[held] = gammas[name]["folds"][fold] = fit(tr)
            if not np.isfinite(g).all():
                raise ValueError("Missing gamma")
            fields[key] = (np.sign(x+g*z)+1)/2 == ds.y
            pairs.append((key,arm))
        for ix,key in ((near,"near"),(slice(None),"dan")):
            np.testing.assert_allclose(np.average(fields[arm][ix], weights=ds.weight[ix]),
                (archive["near"] if key == "near" else archive)["metrics"][arm+".acc"])
    pairs += [("A2-160"+suffix,"H60"+suffix) for suffix in ("",".near",".dan")]
    result = dict(gamma=fits)
    for name,mask in (("near",near),("dan",np.ones_like(near))):
        row = e.ev.paired(ds,family,mask,{k:v.astype(float) for k,v in fields.items()},pairs,b.DRAWS)
        result[name] = row
        print(name,row["metrics"],flush=True)
        for k,stat in row["contrasts"].items():
            print(k,stat["delta"],stat["account95"],flush=True)
    return result


def trajectory(ds,family,archive):
    kai = (family[ds.ia]==623951)|(family[ds.ib]==623951)
    groups = dict(all=np.ones_like(kai),kai=kai,other=~kai)
    results = {}
    for arm in arms:
        scores = {}
        for stage in (30,50,90):
            d,u = read_scores(ds,arm,stage)
            scores[str(stage)] = np.stack((d,u))
            if stage>30:
                scores[str(stage)+"d"] = np.stack((d,np.zeros_like(u)))
        values,_,_ = e.budget.validate(ds,family,scores)
        losses = {k:values[k+".sat"] for k in scores}
        for stage in ("30","50","90"):
            np.testing.assert_allclose(np.average(losses[stage],weights=ds.weight),
                                       archive[stage]["metrics"][arm+".sat"],atol=1e-10,rtol=0)
        losses["early"] = (losses["30"]-losses["50"])*100000/(499899-300023)
        losses["late"] = (losses["50"]-losses["90"])*100000/(896479-499899)
        comparisons = [("late","early"),("50","30"),("90","50"),("90d","50d")]
        results[arm] = {k:e.ev.paired(ds,family,mask,losses,comparisons,b.DRAWS)
                        for k,mask in groups.items()}
        for k,row in results[arm].items():
            print(arm,k,row["metrics"],row["contrasts"]["late-early"]["account95"],flush=True)
    return results


def main():
    src = b.bb.ROOT/"validation.json"
    archive = e.read(src)["modes"]
    ds = p4.evaluation("val",dan=True)
    family = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    a = crossfit(ds,family,archive["dan"]["90"])
    ds2 = p4.evaluation("val")
    np.testing.assert_array_equal(ds.ids,ds2.ids)
    t = trajectory(ds2,family,archive["full"])
    e.ev.write(b.bb.ROOT/"a2160_probe.json",dict(script=e.sha(__file__),reference=e.sha(src),
               seed=1,split="val",gamma=a,trajectory=t))


if __name__ == "__main__":
    main()
