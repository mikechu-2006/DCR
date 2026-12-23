"""Audit the locked midpoint results and separate training effects from readout changes."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_midtrain_eval as ev

e, c = ev.e, ev.c
DEST = ev.ROOT / "evaluation"


def main():
    path = DEST / "val_fit.json"
    spec = e.read(path)
    assert ev.verify(spec["arms"]) == spec["files"] and e.sha(ev.__file__) == spec["source"]
    result = {"fit": e.sha(path)}
    frames = e.p4.ChartCache().frames
    for split in ("val", "test"):
        s = c.Sample(split, frames)
        out = result[split] = {}
        fields = {}
        for arm in spec["arms"]:
            sample = dict(ev.members(s, arm, spec["files"]))["ensemble"]
            for mode in ev.MODES:
                par = spec["parameters"][arm]["ensemble"][mode]
                x = ev.observed(sample) if mode == ev.OBS else sample.diff(sample.roots[c.GRID.index(par["a"])])
                acc = ((1+np.sign(x))/2 == s.ds.y).astype(float)
                if split == "test":
                    frozen = e.read(DEST / (mode+".json"))
                    assert frozen["fit"] == result["fit"]
                for group in ("full", "dan"):
                    z = c.apply(sample, x, par[group])
                    loss = c.old.loss(s.ds.y, z)
                    mask = (s.all if group == "full" else s.dan)
                    if split == "test":
                        expected = frozen["by_seed"][arm]["ensemble"][group]
                        np.testing.assert_allclose([s.mean(loss, mask), s.mean(acc, mask)],
                                                   [expected["nll"], expected["acc"]], atol=1e-11, rtol=0)
                    if mode == "val_selected" or (mode == ev.OBS and group != "full"):
                        continue
                    if group == "full" and mode == "fixed06":
                        continue
                    tag = arm+mode
                    fields.setdefault(group, {})[tag] = loss
                    fields[group][tag+"_acc"] = acc
        for group in ("full", "dan"):
            modes = ("fixed04",ev.OBS) if group == "full" else ("fixed04","fixed06")
            x, y = modes
            contrasts = [("A"+y, "A"+x)] + [(a+y, "A"+y) for a in "BF"]
            contrasts += [(a+"_acc", b+"_acc") for a,b in contrasts]
            masks = {group: (s.all if group == "full" else s.dan)}
            if group == "dan":
                masks.update(near=s.near, outer=s.dan & ~s.near, core=s.band(width=.005))
            for k, mask in masks.items():
                row = out[k] = s.paired(mask, fields[group], contrasts)
                print(split, k, row["pairs"], {n:round(v,7) for n,v in row["metrics"].items()}, flush=True)
                print({n:[round(a,7) for a in [v["delta"], *v["account95"]]] for n,v in row["contrasts"].items()})
    e.ev.write(DEST/"readout_check.json", result)


if __name__ == "__main__":
    main()
