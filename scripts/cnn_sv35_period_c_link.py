"""Period C probability links on held-out training accounts and original validation families."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_period_c as clean, cnn_p4 as p4
from scripts import cnn_sv35_player_oracle as po, cnn_sv35_calibration as cv
from scripts import cnn_sv35_nocap_old_target as target
from scripts import cnn_sv35_oracle_sampling_fit as fit

KINDS = ("bt", "fixed", "floor", "sat", "sat8", "sat015")
OUT = p4.RUN_DIR / "period/links"


def losses(x, t, par):
    beta, e, rho = par
    if e == 0:
        z = beta * x / (1 + rho * beta * x)
        return np.logaddexp(0.0, -z) + t * z
    q = po.reversal(x, par)
    return -t * np.log(q) - (1 - t) * np.log1p(-q)


def calibrate(x, t, w, kind, cached=None):
    if kind in ("sat8", "sat015"):
        cap = 8.0 if kind == "sat8" else np.log(0.985 / 0.015)

        def fun(b):
            return w @ losses(x, t, (float(np.exp(b)), 0.0, 1 / cap))

        result = minimize_scalar(
            fun,
            method="bounded",
            bounds=(np.log(0.05), np.log(5.0)),
            options={"xatol": 1e-9},
        )
        assert (
            result.success
            and result.fun <= min(fun(np.log(a)) for a in (0.05, 1.0, 5.0)) + 1e-7
        )
        return float(np.exp(result.x)), 0.0, float(1 / cap)
    if cached is not None:
        return tuple(cached[kind])
    return po.calibrate(x, t, w, kind)


def summary(w, account, loss):
    group = np.unique(account, return_inverse=True)[1]
    mass = np.bincount(group, weights=w)
    rng = np.random.default_rng(20261221)
    draws = rng.integers(0, len(mass), (2000, len(mass)), dtype=np.int32)
    denom = mass[draws].sum(1)
    out = dict(
        pairs=len(w),
        nll={k: float(np.average(v, weights=w)) for k, v in loss.items()},
        diff={},
    )
    for a, b in [
        ("fixed", "bt"),
        ("floor", "bt"),
        ("sat", "bt"),
        ("floor", "fixed"),
        ("floor", "sat"),
        ("sat8", "bt"),
        ("sat8", "fixed"),
        ("sat015", "fixed"),
        ("sat8", "sat"),
    ]:
        dif = np.bincount(group, weights=w * (loss[a] - loss[b]))
        out["diff"][a + "-" + b] = [
            float(dif.sum() / w.sum()),
            *np.percentile(dif[draws].sum(1) / denom, [2.5, 97.5]).tolist(),
        ]
    return out


def oracle(cache=None):
    rows = clean.load_records("train")
    chart, ids = pd.factorize(rows.beatmap_id, sort=True)
    users, accounts = pd.factorize(rows.player_id_base, sort=True)
    fold = (
        pd.util.hash_pandas_object(
            pd.Series(accounts).astype(str), index=False
        ).to_numpy()
        % po.K
    ).astype(np.int8)
    groups = rows.groupby("player_id", sort=False)
    i, j = np.concatenate(
        [
            ix[np.array(np.triu_indices(len(ix), 1))]
            for ix in groups.indices.values()
            if len(ix) > 1
        ],
        axis=1,
    ).astype(np.int32)
    assert np.array_equal(users[i], users[j])
    user = users[i]
    f = fold[user]
    w = 2.0 / (groups.beatmap_id.transform("size").to_numpy()[i] - 1)
    loss = rows.loss.to_numpy(float)
    y = 0.5 + 0.5 * np.sign(loss[j] - loss[i])
    a, b = chart[i], chart[j]
    ref = json.loads((po.ROOT / "a995_c.json").read_text())
    assert len(y) == ref["pairs"] == clean.manifest()["inventory"]["pairs"]
    assert ref["source"] == po.combo.train.digest(
        p4.RUN_DIR / "period/plans/C/plans.json"
    )
    with np.load(fit.ROOT / "a995_c.npz") as tab:
        for k, v in fit.metadata("a995_c").items():
            assert tab[k].item() == v
        d, u, count = tab["d"], tab["u"], tab["count"]
    assert d.shape == u.shape == count.shape == (po.K, len(ids))
    values = {kind: np.full(len(y), np.nan) for kind in KINDS}
    params = []
    for k in range(po.K):
        ok = (count[k, a] > 0) & (count[k, b] > 0)
        ca = (f == (k + 1) % po.K) & ok
        ev = (f == k) & ok
        assert (
            ca.sum() == ref["folds"][k]["cal"] and ev.sum() == ref["folds"][k]["eval"]
        )
        cx, ct = po.oriented(d[k], u[k], a[ca], b[ca], y[ca])
        x, t = po.oriented(d[k], u[k], a[ev], b[ev], y[ev])
        pars = {}
        for kind in KINDS:
            par = pars[kind] = calibrate(
                cx, ct, w[ca], kind, cache["params"][k] if cache else None
            )
            values[kind][ev] = losses(x, t, par)
        np.testing.assert_allclose(pars["bt"][0], ref["folds"][k]["beta"])
        params.append(pars)
        print("Oracle", k, pars, flush=True)
    ok = np.isfinite(values["bt"])
    assert all(np.array_equal(ok, np.isfinite(v)) for v in values.values())
    res = summary(w[ok], user[ok], {k: v[ok] for k, v in values.items()})
    np.testing.assert_allclose(
        res["nll"]["bt"], ref["results"]["all"]["nll"]["du_bt"], atol=1e-10, rtol=0
    )
    res.update(params=params, coverage=w[ok].sum() / w.sum())
    return res


def validation(mode, cache=None):
    ref = json.loads((p4.RUN_DIR / "period/validation.json").read_text())
    ds = p4.evaluation("val", dan=mode == "dan")
    families = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    splits = list(cv.make_folds(ds, families, "family"))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([ev for _, _, ev in splits])), np.arange(len(ds.y))
    )
    out = dict(seeds=[])
    mean = {k: np.zeros(len(ds.y)) for k in KINDS}
    for seed in range(3):
        folder = p4.RUN_DIR / "period/C/A" / str(seed) / "joint"
        cfg = json.loads((folder / "config.json").read_text())
        assert (
            cfg["train_rows"] == clean.manifest()["train"]
            and cfg["schedule"] == clean.manifest()["seeds"][str(seed)]["digest"]
        )
        assert cfg["objective"] == "bt" and cfg["ln_half"] and cfg["sigma_ms"] == 0
        src = folder / "val_scores.csv"
        assert po.combo.train.digest(src) == ref["proof"]["C" + str(seed)]["val"]
        frame = (
            pd.read_csv(src, float_precision="round_trip")
            .set_index("beatmap_id", verify_integrity=True)
            .loc[ds.ids]
        )
        assert (frame.u == 0).all()
        x, t = po.oriented(
            frame.score.to_numpy(), frame.u.to_numpy(), ds.ia, ds.ib, ds.y
        )
        row = dict(params={}, nll={}, folds={})
        for kind in KINDS:
            vals = np.full(len(ds.y), np.nan)
            pars = []
            for fold_idx, (_, ca, ev) in enumerate(splits):
                par = calibrate(
                    x[ca],
                    t[ca],
                    ds.weight[ca],
                    kind,
                    {
                        key: val[fold_idx]
                        for key, val in cache["seeds"][seed]["folds"].items()
                    }
                    if cache
                    else None,
                )
                vals[ev] = losses(x[ev], t[ev], par)
                pars.append(par)
            assert np.isfinite(vals).all()
            mean[kind] += vals / 3
            row["folds"][kind] = pars
            row["params"][kind] = calibrate(
                x, t, ds.weight, kind, cache["seeds"][seed]["params"] if cache else None
            )
            row["nll"][kind] = np.average(vals, weights=ds.weight)
        np.testing.assert_allclose(
            row["nll"]["bt"],
            ref[mode]["all"]["by_seed"]["C" + str(seed)],
            atol=1e-9,
            rtol=0,
        )
        out["seeds"].append(row)
        print(mode, seed, row["nll"], row["params"], flush=True)
    out["all"] = summary(ds.weight, ds.account, mean)
    if mode == "dan":
        mask = target.near_threshold(ds)
        out["near"] = summary(
            ds.weight[mask], ds.account[mask], {k: v[mask] for k, v in mean.items()}
        )
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    name = sys.argv[1]
    assert name in ("oracle", "full", "dan")
    cache = None
    if "--reuse" in sys.argv:
        cache = json.loads((OUT / (name + ".json")).read_text())
    res = oracle(cache) if name == "oracle" else validation(name, cache)
    if cache:
        for key, v in cache.get("all", cache)["nll"].items():
            np.testing.assert_allclose(
                res.get("all", res)["nll"][key], v, rtol=0, atol=1e-10
            )
    OUT = OUT / "shape"
    OUT.mkdir(exist_ok=True)
    (OUT / (name + ".json")).write_text(
        json.dumps(res, indent=2, allow_nan=False) + "\n"
    )
    print(name, res.get("all", res)["nll"], flush=True)
