"""Locked fixed180 duration diagnostic. All temperatures are fitted on validation only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import EvalSet, development_rows, validation_set  # noqa: E402
from dcr.cnn_dan_eval import target_set  # noqa: E402
from scripts.cnn_length_predict import ARMS, RUN, digest, rf  # noqa: E402
from scripts.cnn_length_reference import reference  # noqa: E402
from scripts.cnn_length_features import features  # noqa: E402
from scripts.cnn_length_gaps import gap_summary  # noqa: E402
from scripts.master_table_fixed180 import pairs  # noqa: E402

MAIN = (*ARMS, "DCR")
CONTRASTS = ("H60-DCR", "H60-M", "H60-L", "H60-XL", "L-M", "XL-M", "XL-L", "H60-T16",
             "H60-T60", "H60-DCR250", "H60avg-DCR", "H60-DCRone")
CUTS = (120, 240)


def target_mask(ds):
    # Filter after constructing all pairs. Leave the original record weights intact.
    binary = (ds.rows.loss.to_numpy() > np.log1p(-.965)).astype(np.int8)
    table = pairs(ds.rows.assign(loss=binary), ds.pos)
    assert np.array_equal(table["ia"], ds.ia) and np.array_equal(table["ib"], ds.ib)
    mask = table["y"] != .5
    assert np.array_equal(table["y"][mask], ds.y[mask])
    return mask


def load_scores(rebuild):
    p4 = validation_set(development_rows())
    old = validation_set(development_rows(legacy=True), legacy=True)
    test = EvalSet(rf.data.load_records(), "test")
    assert len(test.ids) == 1357 and len(test.y) == 838959 and np.isclose(test.weight.sum(), 97745)
    legacy = EvalSet(rf.data.load_records(rf.data.LEGACY_SPLIT), "test")
    assert legacy.ids == test.ids
    for k in ("ia", "ib", "weight", "account", "y"):
        assert np.array_equal(getattr(legacy, k), getattr(test, k))
    ref, raw, audit = reference(old, test.ids)
    info = json.loads((RUN / "predict.json").read_text())
    assert digest(RUN / "scores.csv") == info["outputs"]
    assert info["checks"] == json.loads((RUN / "check.json").read_text())
    assert info["script"] == digest(Path(__file__).with_name("cnn_length_predict.py"))
    table = pd.read_csv(RUN / "scores.csv", float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    assert sorted(table[table.split == "test"].index) == test.ids
    check = table[table.split == "val"]
    assert len(check) == 64 and set(check.index) <= set(p4.ids)
    if rebuild or not (RUN / "features.csv").exists():
        features(test.ids).to_csv(RUN / "features.csv")
    f = pd.read_csv(RUN / "features.csv", float_precision="round_trip").set_index("beatmap_id").loc[test.ids]
    np.testing.assert_allclose(f.seconds*100, table.loc[test.ids, "n_frames"], rtol=0, atol=1e-8)
    od = pd.read_csv(RUN / "od.csv", float_precision="round_trip").set_index("beatmap_id")
    assert np.array_equal(f.od, od.loc[test.ids, "od"])
    control = {"replay": {}, "reference": audit, "inference": info, "features": digest(RUN / "features.csv")}
    cnns = pd.DataFrame(index=p4.ids)
    for arm in ARMS:
        for seed in range(3):
            path = rf.OUTPUT / str(seed) / arm
            name = f"{arm}_{seed}"
            row = json.loads((path / "result.json").read_text())
            assert row["val_scores_sha256"] == digest(path / "val_scores.csv")
            assert row["checkpoint_sha256"] == info["checks"]["models"][name] == digest(path / "final.pt")
            frames = pd.read_csv(path / "val_scores.csv", float_precision="round_trip").set_index("beatmap_id")
            cnns[name] = frames.loc[p4.ids].score
            raw[name] = table.loc[test.ids, name]
            difference = (cnns.loc[check.index, name] - check[name]).abs()
            assert np.array_equal(frames.loc[check.index, "n_frames"], check.n_frames) and difference.max() < .01
            control["replay"][name] = dict(mae=difference.mean(), maximum=difference.max())
        keys = [f"{arm}_{i}" for i in range(3)]
        for data in (cnns, raw):
            data[arm+"avg"] = data[keys].mean(axis=1)
    assert not raw.isna().any().any()
    return test, p4, old, cnns, ref, raw, f, control


def calibrate(p4, old, cnn, ref, mode):
    scales = {}
    for ds, data in ((p4, cnn), (old, ref)):
        val = target_set(ds) if mode == "dan" else ds
        for name in data:
            metrics = val.evaluate(data[name].to_dict())
            if name.split("_")[0] in ARMS:
                arm, seed = name.split("_")
                row = json.loads((rf.OUTPUT / seed / arm / "result.json").read_text())
                np.testing.assert_allclose(row["dan" if mode == "dan" else "validation"]["nll"],
                                           metrics["nll"], atol=1e-10, rtol=0)
            scales[name] = metrics["beta"]
    return scales


def losses(ds, raw, scales):
    values, probs = {}, {}
    assert list(raw.index) == ds.ids
    for name in raw:
        x = raw[name].to_numpy()
        values[name] = ds.losses(x, scales[name])
        if name in ("DCR", "T16", "T60", "DCR250") or name.split("_")[0] in ARMS:
            probs[name] = expit((x[ds.ib]-x[ds.ia])*scales[name])
    for arm in ARMS:
        cols = [f"{arm}_{s}" for s in range(3)]
        for data in (values, probs):
            data[arm] = sum(data[k] for k in cols)/3
    values["DCRone"] = sum(values[f"DCR_s{i}"] for i in range(5))/5
    return values, probs


def groups(ds, f):
    a, b = ds.ia, ds.ib
    dur = f.seconds.to_numpy()
    mn, mx = np.minimum(dur[a], dur[b]), np.maximum(dur[a], dur[b])
    out = {"all": np.ones(len(a), bool), "SS": mx <= 120, "cross120": (mn <= 120) & (mx > 120),
           "both_long": mn > 120, "x2": mx >= 2*mn, "close": mx <= 1.25*mn}
    bins = np.digitize(dur, CUTS, right=True)
    for i, u in enumerate("SML"):
        for j, v in enumerate("SML"):
            if i <= j:
                out[u+v] = (np.minimum(bins[a], bins[b]) == i) & (np.maximum(bins[a], bins[b]) == j)
    for key, cut in [("nps", 9.096009852756197), ("ln_fraction", .1), ("gap_fraction", 0),
                     ("peak16_to_mean", 1.35), ("peak_to_mean", 1.7)]:
        flag = (f[key].to_numpy() > cut).astype(int)
        for level in (0, 1, 2):
            out[f"{key}_{level}"] = flag[a]+flag[b] == level
    out["same_od"] = f.od.to_numpy()[a] == f.od.to_numpy()[b]
    out["diff_od"] = ~out["same_od"]
    for key in ("SS", "cross120", "both_long"):
        out[key+"_dense"] = out[key] & out["nps_2"]
        out[key+"_both_ln"] = out[key] & out["ln_fraction_2"]
        out[key+"_both_tap"] = out[key] & out["ln_fraction_0"]
        out[key+"_mixed_ln"] = out[key] & out["ln_fraction_1"]
    for left, right in zip([0, 60, 120, 180, 240, 360], [60, 120, 180, 240, 360, np.inf]):
        out["max_"+str(left)] = (mx > left) & (mx <= right)
    return out


def by_account(ds, mask, contrasts):
    # The same 2000 draws of the accounts in a group for all its contrasts.
    acc, w = ds.account[mask], ds.weight[mask]
    mass = np.bincount(acc, weights=w, minlength=ds.account.max()+1)
    keep = mass > 0
    points = np.stack([mass] + [np.bincount(acc, weights=w*d[mask], minlength=len(mass))
                                 for d in contrasts.values()], axis=1)[keep]
    rng = np.random.default_rng(20261216)
    sims = []
    for _ in range(20):
        sampled = rng.integers(len(points), size=(100, len(points)))
        counts = np.bincount((sampled + np.arange(100)[:, None]*len(points)).ravel(),
                             minlength=100*len(points)).reshape(100, -1)
        means = counts @ points
        sims.append(means[:, 1:]/means[:, :1])
    q = np.quantile(np.vstack(sims), [.025, .975], axis=0)
    return {k: q[:, i].tolist() for i, k in enumerate(contrasts)}


def leave_set(ds, mask, f, delta):
    family, codes = np.unique(f.family, return_inverse=True)
    a, b = codes[ds.ia[mask]], codes[ds.ib[mask]]
    def kept(w):
        return w.sum()-np.bincount(a, weights=w, minlength=len(family))-np.bincount(
            b, weights=w*(b != a), minlength=len(family))
    w = ds.weight[mask]
    mass = kept(w)
    if min(mass) <= 0:
        return None
    result = kept(w*delta[mask])/mass
    return dict(min=result.min(), max=result.max(), min_without=int(family[result.argmin()]),
                max_without=int(family[result.argmax()]))


def summarize(ds, f, loss, prob, extended):
    contrasts = {k: loss[a]-loss[b] for k in CONTRASTS for a, b in [k.split("-")]}
    report = {}
    for name, m in groups(ds, f).items():
        if not m.any():
            continue
        weight = ds.weight[m]
        w = weight/weight.sum()
        share = weight.sum()/ds.weight.sum()
        nll = {k: float(w @ v[m]) for k, v in loss.items()}
        delta = {k: float(w @ v[m]) for k, v in contrasts.items()}
        row = dict(pairs=int(m.sum()), share=share, nll=nll, delta=delta,
                   contribution={k: share*v for k, v in delta.items()},
                   accounts=len(np.unique(ds.account[m])))
        if name in ("SS","SM","SL","MM","ML","LL","all","both_long","cross120","x2","close") or name.startswith("ln_"):
            row["seed_gaps"] = {k: [nll[f"{k}_{i}"]-nll["DCR"] for i in range(3)] for k in ARMS}
            row["loo"] = {k: leave_set(ds, m, f, contrasts[k]) for k in ("H60-DCR", "H60-M", "H60-L")}
            if extended:
                row["ci95"] = by_account(ds, m, contrasts)
        report[name] = row
    for partition in (("SS", "SM", "SL", "MM", "ML", "LL"), ("SS","cross120","both_long")):
        assert sum(report[k]["pairs"] for k in partition) == len(ds.y)
        for k in contrasts:
            v = sum(report[g]["contribution"][k] for g in partition)
            np.testing.assert_allclose(report["all"]["delta"][k], v, rtol=0, atol=1e-12)
    return report

def residuals(ds, f, prob, mask):
    """Compare predicted and observed chances of the higher-feature chart being harder."""
    out = {}
    a, b = ds.ia, ds.ib
    for key in ("seconds", "nps", "notes", "ln_fraction", "gap_fraction", "peak16_to_mean",
                "peak_to_mean", "od", "chord_fraction"):
        x = f[key].to_numpy()
        s = np.sign(x[b]-x[a])
        m = mask & (s != 0) & (ds.y != .5)
        if not m.any():
            continue
        w = ds.weight[m]
        w = w/w.sum()
        def signed(v):
            return float(.5 + w @ ((v[m]-.5)*s[m]))
        out[key] = dict(pairs=int(m.sum()), observed=signed(ds.y),
                        predicted={k: signed(prob[k]) for k in (*MAIN, "T16", "T60")})
    return out


def analyze(test, f, raw, scales, mode, extended):
    from copy import copy
    ds = copy(test)
    if mode == "dan":
        m = target_mask(test)
        for name in ("ia", "ib", "weight", "account", "y"):
            setattr(ds, name, getattr(test, name)[m])
        assert len(ds.y) == 308874
    loss, prob = losses(ds, raw, scales)
    report = summarize(ds, f, loss, prob, extended)
    if mode == "full":
        np.testing.assert_allclose(report["all"]["nll"]["DCR"], .526728, atol=1e-6, rtol=0)
    print(mode, "share", *MAIN, "T16 T60 H60avg DCRone H60-DCR H60-M", flush=True)
    for k in ("all","SS","SM","SL","MM","ML","LL","cross120","both_long","x2","close",
              "ln_fraction_0","ln_fraction_1","ln_fraction_2"):
        row = report[k]
        print(k, *(f"{v:.6f}" for v in (row["share"], *(row["nll"][a] for a in
              (*MAIN, "T16","T60","H60avg","DCRone")), row["delta"]["H60-DCR"],row["delta"]["H60-M"])), flush=True)
    masks = groups(ds, f)
    bias = {k: residuals(ds, f, prob, masks[k]) for k in ("all","x2","SS","cross120","both_long","LL")}
    out = dict(groups=report, scales=scales, directional=bias, weight=float(ds.weight.sum()))
    if extended:
        out["gaps"] = gap_summary(ds, f, {k: loss[k] for k in MAIN})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Skip uncertainty and gap analysis")
    parser.add_argument("--rebuild-features", action="store_true")
    args = parser.parse_args()
    test, p4, old, cnns, ref, raw, f, audit = load_scores(args.rebuild_features)
    out = dict(audit=audit, split="common_test", cnn="mean of three independently scaled losses",
               reference="endpoint 16+60, original five-head averages, no external features",
               thresholds_seconds=CUTS, target=.965, calibration="respective validation, fixed across test bins")
    for mode in ("dan", "full"):
        scales = calibrate(p4, old, cnns, ref, mode)
        out[mode] = analyze(test, f, raw, scales, mode, not args.quick)
    rf.train.dump(RUN / ("quick.json" if args.quick else "summary.json"), out)


if __name__ == "__main__":
    main()
