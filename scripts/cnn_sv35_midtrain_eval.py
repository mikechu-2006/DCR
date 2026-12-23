"""Fixed single-chart queries and observed-ACC diagnostics in separate reports."""
import argparse
from copy import copy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_curve_midpoint as mid, cnn_sv35_midtrain_train as mt

c, e = mid.c, mid.e
ROOT = mt.plan.ROOT
MEMBERS = (0, 1, 2, "ensemble")
FIXED = {"fixed04": .4, "fixed06": .6}
OBS = "observed_pair"
MODES = (*FIXED, "val_selected", OBS)


def verify(arms):
    report = {}
    charts = e.p4.chart_table()
    ids = {part: sorted(charts.index[charts.split == part]) for part in e.p4.PARTS}
    for seed in range(3):
        source = c.scan.folder(seed)
        cfg = e.read(source/"config.json")
        if not mt.job.check(source, cfg):
            raise ValueError(source)
        ctx = None, ids, None, None, e.read(mt.exp.base.moments.STATS), dict(seed=seed, protocol="",
                manifest="", train_rows="", old90_source="", old90_manifest="")
        net, expected, draws = mt.old.continuation(ctx, "L")
        for key in ("plan", "parent_state", "offset", "steps", "total_views", "retained", "recipe",
                    "parameters", "random_mirror", "phase_ms", "power", "scale", "ridge", "sources"):
            if expected[key] != cfg[key]:
                raise ValueError(f"Unpaired L seed {seed} {key}")
        report[f"A{seed}"] = dict(model=e.sha(source/"final.pt"), curve=e.sha(c.OUT/f"seed{seed}.npz"))
        mt.thresholds(seed, expected, draws)
        for arm in arms:
            if arm == "A":
                continue
            folder = ROOT / arm / str(seed)
            actual = dict(expected, budget_arm=arm, dynamic_fraction=mt.MIX[arm])
            e.check(report, folder, (net, actual, draws))
            receipt = e.read(folder/"verified.json")
            if receipt != dict(curve=e.sha(folder/"curve.npz"), model=e.sha(folder/"final.pt")):
                raise ValueError("Changed scan")
            report[f"{arm}{seed}"] = receipt
    return report


def read_models(s, arm, files):
    if arm == "A":
        return s.curves, np.stack([s.scores["L"][str(i)][1] for i in range(3)])
    part = s.ds.split
    scans, us = [], []
    for seed in range(3):
        folder = ROOT / arm / str(seed)
        ref = files[f"{arm}{seed}"]
        path = folder/"curve.npz"
        if e.sha(path) != ref["curve"]:
            raise ValueError(path)
        d, u = e.audit.predictions(folder, s.ds.ids, part)
        with np.load(path, allow_pickle=False) as f:
            if int(f["seed"]) != seed or str(f["model"]) != ref["model"]:
                raise ValueError("Wrong model")
            np.testing.assert_array_equal(f["grid"], c.GRID)
            np.testing.assert_array_equal(f[part+"_ids"], s.ds.ids)
            curve = f[part].astype(float)
        np.testing.assert_array_equal(curve[:, 2+c.scan.ANCHOR], d)
        if not np.isfinite(curve).all() or np.any(np.diff(curve[:, 2:], axis=1) >= 0):
            raise ValueError("Invalid threshold scan")
        scans.append(curve)
        us.append(u)
    return np.stack(scans), np.stack(us)


def members(s, arm, files):
    curves, scales = read_models(s, arm, files)
    for seed in MEMBERS:
        v = copy(s)
        curve, u = (curves.mean(0), scales.mean(0)) if seed == "ensemble" else (curves[seed], scales[seed])
        v.roots = curve[:, 2:].T
        v.inv = np.exp(.5*(np.log(2.)-np.logaddexp(2*u[v.a], 2*u[v.b])))
        yield str(seed), v


def observed(s):
    p = mt.plan.MAPPING
    return mid.query(s, mid.coord(mid.mean_log(s), p["anchor"], p["power"]))


def fit(s):
    if s.ds.split != "val":
        raise ValueError("Validation only")
    def row(x, a):
        full, dan = c.fit(s, x, s.all), c.fit(s, x, s.dan)
        return dict(a=a, full=full, dan=dan, val_nll=s.mean(c.old.loss(s.ds.y, c.apply(s, x, full)), s.all))
    grid = {a: row(s.diff(r), a) for a, r in zip(c.GRID, s.roots, strict=True)}
    return {**{key: grid[a] for key, a in FIXED.items()},
            "val_selected": min(grid.values(), key=lambda r: r["val_nll"]),
            OBS: row(observed(s), None)}


def score(s, mode, params):
    if mode == OBS:
        x = observed(s)
        rho = None
    else:
        d = s.roots[c.GRID.index(params["a"])]
        x = s.diff(d)
        rho = mid.player_spearman(d, s.ds.rows, s.ds.pos)[0]
    z = c.apply(s, x, params["full"])
    zd = c.apply(s, x, params["dan"])
    fields = dict(nll=c.old.loss(s.ds.y, z), dan_nll=c.old.loss(s.ds.y, zd),
                  acc=((np.sign(x)+1)/2 == s.ds.y).astype(float))
    return fields, rho


def evaluate(s, mode, spec):
    arms = spec["arms"]
    groups = dict(full=s.all, dan=s.dan, near=s.near, core=s.band(width=.005))
    out = dict(by_seed={}, single={}, ensemble={})
    values = {"single": {}, "ensemble": {}}
    for arm in arms:
        by_seed = out["by_seed"][arm] = {}
        for seed, sample in members(s, arm, spec["files"]):
            params = spec["parameters"][arm][seed][mode]
            fields, rho = score(sample, mode, params)
            row = by_seed[seed] = dict(a=params["a"], spearman=rho)
            for name, mask in groups.items():
                key = "nll" if name == "full" else "dan_nll"
                row[name] = dict(nll=s.mean(fields[key], mask), acc=s.mean(fields["acc"], mask))
            if mode == OBS and seed == "ensemble":
                row["cycles"] = mid.cycles(sample, observed(sample))
            for k, val in fields.items():
                name = f"{arm}_{k}"
                if seed == "ensemble":
                    values["ensemble"][name] = val
                elif name not in values["single"]:
                    values["single"][name] = val/3
                else:
                    values["single"][name] += val/3
        if mode != OBS:
            out["single"][arm+"_spearman"] = np.mean([by_seed[str(i)]["spearman"] for i in range(3)])
            out["ensemble"][arm+"_spearman"] = by_seed["ensemble"]["spearman"]
    for agg, fields in values.items():
        for name, mask in groups.items():
            metrics = ("nll" if name == "full" else "dan_nll", "acc")
            subset = {a+"_"+k: fields[a+"_"+k] for a in arms for k in metrics}
            pairs = [(a+"_"+k, b+"_"+k) for i, a in enumerate(arms) for b in arms[:i] for k in metrics]
            out[agg][name] = s.paired(mask, subset, pairs)
    print(mode, out["ensemble"]["full"]["metrics"], out["ensemble"]["dan"]["metrics"], flush=True)
    return out


def main(baseline=False):
    arms = ["A"] if baseline else ["A", "B", "F"]
    dest = ROOT / ("baseline_check" if baseline else "evaluation")
    dest.mkdir(exist_ok=True, parents=True)
    spec = dict(protocol=e.p4.PROTOCOL, arms=arms, files=verify(arms), parameters={}, source=e.sha(__file__))
    frames = e.p4.ChartCache().frames
    val = c.Sample("val", frames)
    for arm in arms:
        spec["parameters"][arm] = {k: fit(v) for k, v in members(val, arm, spec["files"])}
        print("Locked", arm, flush=True)
    path = dest/"val_fit.json"
    e.ev.write(path, spec)
    spec = e.read(path)
    test = c.Sample("test", frames)
    if (len(test.w), test.dan.sum(), test.near.sum(), test.band(width=.005).sum()) != (788061,288509,37520,9388):
        raise ValueError("Wrong population")
    ref = e.read(c.OUT/"midpoint.json")
    for mode, key in zip(MODES, ("L", "dan", "fixed", "tuned"), strict=True):
        result = evaluate(test, mode, spec)
        check = result["ensemble"]
        for group in ("full", "dan", "near", "core"):
            np.testing.assert_allclose(check[group]["metrics"]["A_acc"], ref[group]["metrics"][key+"_acc"],
                                       atol=1e-10, rtol=0)
        np.testing.assert_allclose(check["full"]["metrics"]["A_nll"], ref["full"]["metrics"][key],
                                   atol=1e-10, rtol=0)
        if mode != OBS:
            np.testing.assert_allclose(check["A_spearman"], ref["spearman"]["scores"][key], atol=1e-10, rtol=0)
        e.ev.write(dest/(mode+".json"), dict(fit=e.sha(path), **result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    main(parser.parse_args().baseline)
