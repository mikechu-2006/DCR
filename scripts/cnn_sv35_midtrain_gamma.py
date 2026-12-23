"""Test whether F benefits from using u in the score as well as the pair scale."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_oracle as ref

ev, e, c = ref.ev, ref.e, ref.ev.c
OUT = ev.ROOT/"evaluation"


def sample(data, part, mode):
    ds = data.evaluation(part, dan=mode=="dan")
    base = ref.scores(ds, mode)["du_sat"]
    u = np.mean([e.audit.predictions(ev.ROOT/"F"/str(seed), ds.ids, part)[1]
                 for seed in range(3)], axis=0)
    correction = e.ev.oriented(ds, (u, u))
    masks = {mode: np.ones(len(ds.y), dtype=bool)}
    if mode == "dan":
        masks["near"] = e.target.near_threshold(ds)
    return SimpleNamespace(ds=ds, w=ds.weight, base=base, corr=correction, masks=masks)


def fit(v):
    assert v.ds.split == "val"
    params = {}
    for name, mask in v.masks.items():
        link = e.budget.fit(v.ds, v.base, mask)
        def logits(s, g, m):
            return e.budget.ha.predict(s.base[m]+g*s.corr[m],link)["sat"]
        def objective(g):
            return np.average(c.old.loss(v.ds.y[mask],logits(v,g,mask)),weights=v.w[mask]) + .0005*g*g
        sol = minimize_scalar(objective,method="bounded",bounds=(-3.,3.),options={"xatol":1e-8})
        if not sol.success:
            raise ValueError(sol.message)
        params[name] = dict(gamma=sol.x, val_pairs=int(mask.sum()),
                            gamma95=c.old.gamma_sensitivity(v,mask,logits))
    params["base"] = dict(gamma=0.)
    for entry in params.values():
        entry["calibration"] = e.budget.fit(v.ds,v.base+entry["gamma"]*v.corr,slice(None))
    return params


def evaluate(t, params):
    assert t.ds.split == "test"
    fields, pairs = {}, []
    for name, entry in params.items():
        x = t.base+entry["gamma"]*t.corr
        row = e.budget.losses(x,t.ds.y,entry["calibration"])
        for key in ("acc","sat"):
            fields[name+"_"+key] = row[key]
            if name != "base":
                pairs.append((name+"_"+key,"base_"+key))
    family = e.p4.chart_table().loc[t.ds.ids].beatmapset_id.to_numpy()
    return {key:e.ev.paired(t.ds,family,mask,fields,pairs,2000) for key,mask in t.masks.items()}


def main():
    datasets = (ref.new.capped,ref.new)
    spec = {data.PROTOCOL:{mode:fit(sample(data,"val",mode)) for mode in ("full","dan")}
            for data in datasets}
    path = OUT/"gamma_val.json"
    e.ev.write(path,spec)
    spec = e.read(path)
    reference = e.read(ref.OUT/"summary.json")["protocols"]
    result = dict(source=e.sha(__file__),locked=e.sha(path),test={})
    for data in datasets:
        key = data.PROTOCOL
        result["test"][key] = {}
        for mode,params in spec[key].items():
            r = evaluate(sample(data,"test",mode),params)
            baseline = reference[key]["test"][mode]["midtrain_F"]["du_sat"]
            for col,metric in (("acc","acc"),("sat","nll")):
                np.testing.assert_allclose(r[mode]["metrics"]["base_"+col], baseline[metric], atol=1e-10, rtol=0)
            result["test"][key][mode] = r
            print(key,mode,{k:(v["gamma"], v.get("gamma95")) for k,v in params.items()})
            for k,v in r.items():
                print(k,v["metrics"],{a:x["account95"] for a,x in v["contrasts"].items()})
    e.ev.write(OUT/"gamma_test.json",result)


if __name__ == "__main__":
    main()
