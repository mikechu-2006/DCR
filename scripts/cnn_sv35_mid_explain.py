"""Frozen diagnostics for MidF and the 500k arms. All fits on validation only."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_midtrain_eval as ev

e, c = ev.e, ev.c
OUT = ev.ROOT / "diagnostic"


def scores(s, spec):
    for arm in ("A", "B", "F"):
        yield arm, dict(ev.members(s, arm, spec["files"]))["ensemble"]
    for arm in ("Old50", "MidB50"):
        curves, us = [], []
        for seed in range(3):
            folder = ev.ROOT.parent / "threshold50" / arm / "V" / str(seed)
            source = (
                folder if arm != "Old50" else ev.ROOT.parent / "old90" / "V" / str(seed)
            )
            path = folder / "curve.npz"
            ref = e.read(folder / "verified.json")
            assert (
                e.sha(path) == ref["curve"]
                and e.sha(source / "final.pt") == ref["model"]
            )
            d, u = e.audit.predictions(source, s.ds.ids, s.ds.split)
            with np.load(path) as f:
                assert int(f["seed"]) == seed and str(f["model"]) == ref["model"]
                np.testing.assert_array_equal(f["grid"], c.GRID)
                np.testing.assert_array_equal(f[s.ds.split + "_ids"], s.ds.ids)
                curve = f[s.ds.split][:, 2:].astype(float)
            np.testing.assert_array_equal(curve[:, c.scan.ANCHOR], d)
            curves.append(curve)
            us.append(u)
        v = ev.copy(s)
        v.roots = np.mean(curves, axis=0).T
        u = np.mean(us, axis=0)
        v.inv = np.exp(0.5 * (np.log(2.0) - np.logaddexp(2 * u[v.a], 2 * u[v.b])))
        yield arm, v


def compare(s, z0, z1, mask):
    hit0, hit1 = [((1 + np.sign(z)) / 2 == s.ds.y) for z in (z0, z1)]
    l0, l1 = [c.old.loss(s.ds.y, z) for z in (z0, z1)]
    fields = dict(
        fixed=hit0,
        other=hit1,
        gain=hit1 & ~hit0,
        harm=hit0 & ~hit1,
        nll0=l0,
        nll1=l1,
        delta_no_flip=(l1 - l0) * (np.sign(z0) == np.sign(z1)),
    )
    return {k: s.mean(v, mask) for k, v in fields.items()}


def run(s, spec, params):
    models = dict(scores(s, spec))
    a = ev.mid.coord(ev.mid.mean_log(s), 0.6, 0.7)
    output = {}
    for mode, mask, q in (("full", s.all, 0.4), ("dan", s.dan, 0.6)):
        row = output[mode] = {}
        logits = {}
        for arm, v in models.items():
            gaps = v.diff(v.roots[c.GRID.index(q)])
            for name, x in (
                ("fixed", gaps * v.inv),
                ("observed", ev.observed(v) * v.inv),
                ("d_only", gaps),
                ("u_A", gaps * models["A"].inv),
            ):
                if name == "u_A" and arm != "F":
                    continue
                tag = arm + "_" + name
                key = mode + "_" + tag
                if s.ds.split == "val":
                    params[key] = e.budget.fit(s.ds, x, mask)
                z = logits[tag] = e.budget.ha.predict(x, params[key])["sat"]
                if (
                    s.ds.split == "test"
                    and arm in spec["arms"]
                    and name in ("fixed", "observed")
                ):
                    file = (
                        ("fixed04" if q == 0.4 else "fixed06")
                        if name == "fixed"
                        else ev.OBS
                    )
                    ref = e.read(ev.ROOT / "evaluation" / (file + ".json"))["by_seed"][
                        arm
                    ]["ensemble"][mode]
                    np.testing.assert_allclose(
                        s.mean(c.old.loss(s.ds.y, z), mask),
                        ref["nll"],
                        atol=1e-10,
                        rtol=0,
                    )
            fixed, obs = logits[arm + "_fixed"], logits[arm + "_observed"]
            row[arm] = compare(s, fixed, obs, mask)
            if mode == "full" and arm == "F":
                hits = {
                    name: ((1 + np.sign(z)) / 2 == s.ds.y).astype(float)
                    for name, z in (("fixed", fixed), ("mid", obs))
                }
                result = s.paired(mask, hits, [("mid", "fixed")])
                lo, hi = result["contrasts"]["mid-fixed"]["account95"]
                row[arm].update(acc_delta_lo=lo, acc_delta_hi=hi)
            if mode == "full" and arm in ("A", "F"):
                for name, use in (
                    ("low", a < 0.3),
                    ("middle", (0.3 <= a) & (a < 0.5)),
                    ("high", a >= 0.5),
                ):
                    row[arm + "_" + name] = dict(
                        weight=s.mean(use, mask), **compare(s, fixed, obs, use)
                    )
        for tag in ("fixed", "d_only", "u_A"):
            row["F_minus_A_" + tag] = compare(
                s,
                logits["A_" + ("d_only" if tag == "d_only" else "fixed")],
                logits["F_" + tag],
                mask,
            )
        row["B50_minus_Old50_observed"] = compare(
            s, logits["Old50_observed"], logits["MidB50_observed"], mask
        )
    return output


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    spec = e.read(ev.ROOT / "evaluation" / "val_fit.json")
    frames = e.p4.ChartCache().frames
    params = {}
    val = run(c.Sample("val", frames), spec, params)
    test = run(c.Sample("test", frames), spec, params)
    e.ev.write(OUT / "frozen.json", dict(val=val, test=test, params=params))
    for mode in test:
        for key, row in test[mode].items():
            print(mode, key, *(f"{k}={v:.6f}" for k, v in row.items()))
