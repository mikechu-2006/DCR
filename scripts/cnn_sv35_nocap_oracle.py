"""Fit separate record-weighted full and dan BT infima. Store only aggregates."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as new
from scripts import cnn_sv35_oracle as oracle, cnn_sv35_midtrain_eval as ev

e = ev.e
OUT = new.RUN_DIR / "oracle"


def scores(ds, mode):
    files = e.read(ev.ROOT/"evaluation/val_fit.json")["files"]
    result = []
    for seed in range(3):
        folder = ev.ROOT/"F"/str(seed)
        curve = folder/"curve.npz"
        ref = files[f"F{seed}"]
        info = e.read(folder/"result.json")
        csv = folder/f"{ds.split}_scores.csv"
        assert e.sha(csv) == info["files"][csv.name] and info["files"]["final.pt"] == ref["model"]
        assert e.sha(curve) == ref["curve"]
        d,u = e.audit.predictions(folder, ds.ids, ds.split)
        with np.load(curve, allow_pickle=False) as z:
            np.testing.assert_array_equal(z[ds.split+"_ids"], ds.ids)
            assert str(z["model"]) == ref["model"]
            ix = list(z["grid"])
            np.testing.assert_array_equal(z[ds.split][:, 2+ix.index(.4)], d)
            result.append((z[ds.split][:, 2+ix.index(.6 if mode == "dan" else .4)], u))
    d,u = np.asarray(result, float).mean(0)
    return {"scalar_bt": d[ds.ib]-d[ds.ia], "du_sat": e.ev.oriented(ds, (d,u))}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    previous = e.read(oracle.OUT/"summary.json")
    report = dict(source=e.sha(__file__), solver=e.sha(oracle.__file__), protocols={})
    for data in (new, new.capped):
        result = report["protocols"][data.PROTOCOL] = dict(manifest=e.sha(data.SPLIT_INFO))
        for split in ("val","test"):
            block = result[split] = {}
            full = data.evaluation(split)
            dan = data.evaluation(split, dan=True)
            i,j = oracle.record_indices(full)
            passed = full.rows.loss.to_numpy(float) <= np.log1p(-.965)
            mask = passed[i] != passed[j]
            for name in ("ia","ib","weight","y"):
                np.testing.assert_array_equal(getattr(full, name)[mask], getattr(dan, name))
            for key,ds in (("full",full),("dan",dan)):
                loss, stats = oracle.fit_chart_constants(len(ds.ids), ds.ia, ds.ib, ds.y, ds.weight)
                row = block[key] = dict(pairs=len(ds.y), weight=float(ds.weight.sum()), oracle=stats)
                if key == "full":
                    row["dan_nll_using_full_scores"] = float(np.average(loss[mask],weights=dan.weight))
                model = row["midtrain_F"] = {}
                diffs = scores(ds, key)
                for kind,diff in diffs.items():
                    params = (e.budget.fit(ds,diff,slice(None)) if split == "val"
                              else result["val"][key]["midtrain_F"][kind]["calibration"])
                    losses = e.budget.losses(diff,ds.y,params)
                    values = losses["bt" if kind=="scalar_bt" else "sat"]
                    model[kind] = dict(calibration=params, nll=float(np.average(values,weights=ds.weight)),
                                       acc=float(np.average(losses["acc"],weights=ds.weight)))
                assert model["scalar_bt"]["nll"] >= stats["nll"] - 1e-10
                if data is new:
                    groups = e.budget.masks(ds, np.zeros(len(ds.ids)), key == "dan")
                    row["strata"] = {k:dict(pairs=int(m.sum()), share=float(ds.weight[m].sum()/ds.weight.sum()),
                                      nll=float(np.average(loss[m], weights=ds.weight[m])))
                                     for k,m in groups.items() if k in ("old","one_high","two_high")}
                    assert row["strata"]["old"]["pairs"] == new.capped.manifest()["coverage"][split]["dan_pairs" if key=="dan" else "pairs"]
                    np.testing.assert_allclose(sum(g["share"]*g["nll"] for g in row["strata"].values()),stats["nll"],atol=1e-12,rtol=0)
                elif split == "test":
                    ref = previous["chart_constants"]["record_all"] if key=="full" else previous["dan_separate_constant_fit"]
                    np.testing.assert_allclose(stats["nll"],ref["nll"],atol=1e-11,rtol=0)
                    table = "fixed04.json" if key=="full" else "fixed06.json"
                    exp = e.read(ev.ROOT/"evaluation"/table)["by_seed"]["F"]["ensemble"][key]
                    for metric in ("nll","acc"):
                        np.testing.assert_allclose(model["du_sat"][metric],exp[metric],atol=1e-10,rtol=0)
                print(data.PROTOCOL,split,key,row,flush=True)
            assert block["full"]["dan_nll_using_full_scores"] >= block["dan"]["oracle"]["nll"] - 1e-10
    e.ev.write(OUT/"summary.json",report)


if __name__ == "__main__":
    main()
