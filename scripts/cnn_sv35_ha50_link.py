"""Fixed BT vs bounded monotone calibration, with validation-only fitting on HA50."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_du_saturation as link

du = link.du
p4, study, ext = du.p4, du.study, du.ext
OUT = du.ROOT / "readout/ha50_link"
PENALTY = .01
CAP = 8.
GAPS = (0., .5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., np.inf)


def load(ds, frames):
    scores, hashes = {}, {}
    source = p4.ROOT / "scripts/cnn_sv35_ha50_export.py"
    for s in ext.SEEDS:
        folder = du.ROOT / "extension/50" / str(s)
        row = ext.read(folder / "result.json")
        cfg = row["config"]
        ext.require(cfg, folder, protocol=p4.PROTOCOL, arm="H60", code="HA", stage="extension",
                    seed=s, target=50, power=2, scale=.4, sv=False, od_input="head",
                    random_mirror=True, jitter=True, phase_ms=20, mirror_prob=.5)
        files = {name: ext.sha(folder / name) for name in ("val_scores.csv", "final.pt", "train_scores.csv")}
        if not files.items() <= row["files"].items():
            raise ValueError("Wrong HA50 endpoint")
        if ds.split == "test":
            folder = OUT / str(s)
            meta = ext.read(folder / "test_meta.json")
            ext.require(meta, folder, seed=s, state=row["state"], files=files,
                        protocol=p4.PROTOCOL, total_views=cfg["total_views"],
                        cache_sha256=ext.sha(p4.history.CACHE_DIR / "index.json"), script=ext.sha(source),
                        val_exact=p4.manifest()["coverage"]["val"]["charts"], charts=len(ds.ids))
            digest = meta["test_sha256"]
        else:
            digest = files["val_scores.csv"]
        f = folder / f"{ds.split}_scores.csv"
        if ext.sha(f) != digest:
            raise ValueError(f"Score file changed: {f}")
        df = pd.read_csv(f, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
        np.testing.assert_array_equal(df.index, ds.ids)
        np.testing.assert_array_equal(df.n_frames, [frames[i] for i in ds.ids])
        scores[str(s)] = ds.vector(df.score.to_dict())
        hashes[str(s)] = dict(model=files["final.pt"], scores=digest)
    scores["ensemble"] = np.mean(list(scores.values()), axis=0)
    return scores, hashes


def calibrate(ds, d):
    if ds.split != "val":
        raise ValueError("Calibration is restricted to validation")
    diff = d[ds.ib] - d[ds.ia]
    beta = du.fit_slope(diff, ds.y, ds.weight)
    check = ds.evaluate(dict(zip(ds.ids, d, strict=True)))
    np.testing.assert_allclose(beta, check["beta"], atol=3e-6, rtol=0)
    a_raw, b_raw = link.fit(diff, ds.y, ds.weight, beta=beta, penalty=PENALTY)
    a = a_raw / beta
    c = b_raw / beta - a / CAP
    if not (.5-1e-10 <= a <= 2+1e-10 and -1e-10 <= c <= 1+1e-10 and a_raw/b_raw <= CAP+1e-10):
        raise ValueError("Invalid parameters")
    return dict(beta=beta, a=a, c=c, limit=a_raw/b_raw)


def predict(diff, params):
    x = diff * params["beta"]
    a, c = params["a"], params["c"]
    z = link.saturate(x, a, a/CAP + c)
    if not (np.isfinite(z).all() and np.max(np.abs(z)) <= CAP and
            np.array_equal(np.sign(diff), np.sign(z))):
        raise ValueError("Invalid bound or reversal")
    return dict(bt=x, sat=z)


def score(ds, d, params):
    diff = d[ds.ib] - d[ds.ia]
    logits = predict(diff, params)
    loss = {k: np.logaddexp(0., z) - ds.y*z for k, z in logits.items()}
    squared = {k: (expit(z)-ds.y)**2 for k, z in logits.items()}
    checks = ds.evaluate(dict(zip(ds.ids, d, strict=True)), beta=params["beta"])
    np.testing.assert_allclose(np.average(loss["bt"], weights=ds.weight), checks["nll"], atol=1e-13)
    return dict(**loss, brier_bt=squared["bt"], brier_sat=squared["sat"],
                correct=((np.sign(diff)+1)/2 == ds.y).astype(float))


def summarize(ds, rows, mask, family):
    w = ds.weight[mask]
    data = {k: v[mask] for k, v in rows.items()}
    means = {k: float(np.average(v, weights=w)) for k, v in data.items()}
    result = dict(**means, delta=means["sat"]-means["bt"], pairs=int(mask.sum()),
                  weight=float(w.sum()/ds.weight.sum()))
    nll = {k: data[k] for k in ("bt", "sat")}
    pairs = [("sat", "bt")]
    ci = study.account_intervals(ds.account[mask], w, nll, pairs, study.DRAWS)
    loo = study.leave_family(family[ds.ia[mask]], family[ds.ib[mask]], w, nll, pairs)
    result.update(account95=ci["sat-bt"], leave_family=loo.get("sat-bt"))
    return result


def bins(ds, d, params, ensemble):
    diff = d[ds.ib]-d[ds.ia]
    likelihood = predict(np.abs(diff), params)
    hit = np.where(diff == 0, .5, np.where(diff > 0, ds.y, 1-ds.y))
    result = []
    for lo, hi in zip(GAPS[:-1], GAPS[1:], strict=True):
        mask = (np.abs(diff) >= lo) & (np.abs(diff) < hi)
        if not mask.any():
            continue
        w = ds.weight[mask]
        rates = {k: float(np.average(expit(z[mask]), weights=w)) for k, z in likelihood.items()}
        change = ensemble["sat"][mask]-ensemble["bt"][mask]
        result.append(dict(left=lo, right=hi if np.isfinite(hi) else None, pairs=int(mask.sum()),
                           weight=float(w.sum()/ds.weight.sum()), observed=float(np.average(hit[mask], weights=w)),
                           **rates, contribution=float(w @ change / ds.weight.sum())))
    return result


def by_outcome(ds, d, ensemble, family):
    """Diagnostic only. Partition the frozen ensemble loss without any further fitting."""
    diff = d[ds.ib]-d[ds.ia]
    high = np.abs(diff) >= 3
    tails = {"below3": ~high, "atleast3": high, "atleast6": np.abs(diff) >= 6}
    direction = np.sign(diff) * np.sign(ds.y - .5)
    delta = ensemble["sat"] - ensemble["bt"]
    mass = ds.weight.sum()
    result = {}
    for name, mask in tails.items():
        item = result[name] = summarize(ds, ensemble, mask, family)
        outcomes = item["outcomes"] = {}
        for label, cond in (("right", direction > 0), ("wrong", direction < 0), ("tie", direction == 0)):
            use = mask & cond
            w = ds.weight[use]
            outcomes[label] = dict(pairs=int(use.sum()), mass=float(w.sum()/mass),
                                   accounts=len(np.unique(ds.account[use])),
                                   contribution=float(w @ delta[use]/mass))
        np.testing.assert_allclose(sum(r["contribution"] for r in outcomes.values()),
                                   item["delta"]*item["weight"], atol=1e-13, rtol=0)
    return result


def evaluate(ds, scores, params, frames, family):
    if ds.split != "test":
        raise ValueError("Expected held-out outcomes")
    rows = {k: score(ds, d, params[k]) for k, d in scores.items()}
    rows["single"] = {k: np.mean([rows[str(s)][k] for s in ext.SEEDS], axis=0)
                      for k in rows["ensemble"]}
    masks = study.duration_masks(ds, frames)
    results = {k: summarize(ds, v, masks["all"], family) for k, v in rows.items()}
    for k in ("ensemble", "single"):
        groups = {cell: summarize(ds, rows[k], masks[cell], family) for cell in study.CELLS}
        for name in ("bt", "sat", "delta"):
            np.testing.assert_allclose(sum(r[name]*r["weight"] for r in groups.values()),
                                       results[k][name], atol=1e-12, rtol=0)
        results[k]["duration"] = groups
    gap = bins(ds, scores["ensemble"], params["ensemble"], rows["ensemble"])
    np.testing.assert_allclose(sum(r["contribution"] for r in gap), results["ensemble"]["delta"],
                               atol=1e-12, rtol=0)
    outcomes = by_outcome(ds, scores["ensemble"], rows["ensemble"], family)
    return dict(coverage=ds.coverage, results=results, bins=gap, tails=outcomes)


def main():
    cache = p4.ChartCache()
    charts = p4.chart_table()
    OUT.mkdir(exist_ok=True, parents=True)
    fits = dict(protocol=p4.PROTOCOL, cap=CAP, penalty=PENALTY, link_sha256=ext.sha(Path(link.__file__)),
                modes={})
    modes = {"full": False, "dan": True}
    for key, dan in modes.items():
        ds = p4.evaluation("val", dan=dan)
        raw, hashes = load(ds, cache.frames)
        params = {k: calibrate(ds, x) for k, x in raw.items()}
        fits["modes"][key] = dict(coverage=ds.coverage, parameters=params, files=hashes)
        print("Validation", key, params["ensemble"], flush=True)
    # Write the complete fitted models before reading outcomes from the test set.
    pinned = OUT / "val_fit.json"
    pinned.write_text(json.dumps(fits, indent=2, allow_nan=False)+"\n")
    frozen = ext.read(pinned)
    result = dict(val_sha256=ext.sha(pinned), draws=study.DRAWS, modes={})
    for key, dan in modes.items():
        ds = p4.evaluation("test", dan=dan)
        raw, hashes = load(ds, cache.frames)
        params = frozen["modes"][key]["parameters"]
        frames = [cache.frames[i] for i in ds.ids]
        family = charts.loc[ds.ids, "beatmapset_id"].to_numpy()
        report = evaluate(ds, raw, params, frames, family)
        result["modes"][key] = dict(**report, files=hashes)
        for mode, row in report["results"].items():
            print(key, mode, {k: v for k, v in row.items() if k != "duration"}, flush=True)
    (OUT / "heldout.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
