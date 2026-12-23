"""Post hoc O/L ranking, scale, target and repeat-play diagnostics. No test fitting."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_eval as e, cnn_length_features as feat  # noqa: E402
from scripts import cnn_sv35_gap_reversals as gap  # noqa: E402

OUT = e.OUT
ARMS = ("O", "Ld", "L", "Old90")
DRAWS = 2000


def loss(y, z):
    return np.logaddexp(0.0, z) - y * z


class Sample:
    def __init__(self, part, frames):
        ds = self.ds = e.p4.evaluation(part)
        self.scores, self.files = e.load(ds, frames)
        self.d, self.u = self.scores["L"]["ensemble"]
        self.a, self.b = ds.ia, ds.ib
        self.w = ds.weight
        self.x = self.d[self.b] - self.d[self.a]
        self.du = self.u[self.b] - self.u[self.a]
        self.logt = 0.5 * (
            np.logaddexp(2 * self.u[self.a], 2 * self.u[self.b]) - np.log(2)
        )
        self.family = e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        rows = ds.rows
        i, j = np.concatenate(
            [
                idx[np.array(np.triu_indices(len(idx), 1))]
                for idx in rows.groupby("player_id", sort=False).indices.values()
                if len(idx) > 1
            ],
            axis=1,
        )
        idx = rows.beatmap_id.map(ds.pos).to_numpy()
        np.testing.assert_array_equal(idx[i], self.a)
        np.testing.assert_array_equal(idx[j], self.b)
        outcome = rows.loss.to_numpy(float)
        np.testing.assert_array_equal(
            0.5 + 0.5 * np.sign(outcome[j] - outcome[i]), ds.y
        )
        self.lo = np.minimum(outcome[i], outcome[j])
        self.hi = np.maximum(outcome[i], outcome[j])
        self.all = np.ones(len(i), bool)
        self.dan = self.band()
        self.near = self.band(width=0.01)
        table = OUT / f"{part}_chart_features.csv"
        if not table.exists():
            feat.features(ds.ids).to_csv(table)
        self.features = pd.read_csv(table, index_col="beatmap_id").loc[ds.ids]
        np.testing.assert_array_equal(self.features.family, self.family)
        np.testing.assert_allclose(
            self.features.seconds * 100, [frames[k] for k in ds.ids]
        )
        self.features["d"] = self.d
        self.features["u"] = self.u

    def band(self, acc=0.965, width=None):
        cut = np.log1p(-acc)
        use = (self.lo <= cut) & (self.hi > cut)
        if width is not None:
            use &= (self.lo >= np.log1p(-(acc + width))) & (
                self.hi <= np.log1p(-(acc - width))
            )
        return use

    def mean(self, x, mask):
        return float(np.average(x[mask], weights=self.w[mask]))

    def paired(self, mask, fields, pairs=()):
        return e.ev.paired(
            self.ds, self.family, mask, fields, pairs, DRAWS if pairs else 0
        )


def ranking(s, fit, ref):
    ds = s.ds
    ranks, metrics = {}, {}
    for k in ARMS:
        for seed, pred in s.scores[k].items():
            diff = e.ev.oriented(ds, pred)
            ranks[k + seed] = ((np.sign(diff) + 1) / 2 == ds.y).astype(float)
        metrics[k + "acc"] = ranks[k + "ensemble"]
    np.testing.assert_array_equal(metrics["Lacc"], metrics["Ldacc"])
    flip = np.sign(s.x) != np.sign(e.ev.oriented(ds, s.scores["O"]["ensemble"]))
    groups = dict(
        full=s.all,
        dan=s.dan,
        near=s.near,
        other_dan=s.dan & ~s.near,
        same_side=~s.dan,
        fixed=~flip,
        changed=flip,
        near_fixed=s.near & ~flip,
        near_changed=s.near & flip,
    )
    for key, mask in [
        ("same_correct", (~flip) & (metrics["Lacc"] == 1)),
        ("same_wrong", (~flip) & (metrics["Lacc"] == 0)),
    ]:
        groups[key] = mask
        groups["near_" + key] = s.near & mask
    for width in (0.005, 0.015, 0.02, 0.025):
        groups[f"near{width}"] = s.band(width=width)
    pairs = [("Lacc", "Oacc"), ("Lacc", "Old90acc")]
    if ds.split == "test":
        for mode, mask in (("full", s.all), ("dan", s.dan)):
            for k in ARMS:
                diff = e.ev.oriented(ds, s.scores[k]["ensemble"])
                params = fit["modes"][mode]["members"]["ensemble"]["parameters"][k]
                z = e.budget.ha.predict(diff, params)["sat"]
                v = metrics[k + mode] = loss(ds.y, z)
                if mode == "full":
                    metrics[k + "conf"] = expit(abs(z))
                np.testing.assert_allclose(
                    s.mean(v, mask),
                    ref["modes"][mode]["members"]["ensemble"]["means"][k + ".sat"],
                    atol=1e-11,
                    rtol=0,
                )
            pairs.extend(
                [
                    ("L" + mode, "O" + mode),
                    ("L" + mode, "Ld" + mode),
                    ("Ld" + mode, "O" + mode),
                ]
            )
    out = {}
    for name, mask in groups.items():
        row = out[name] = s.paired(
            mask,
            metrics,
            pairs
            if name in ("near", "dan", "full", "near0.005", "near0.015", "near0.02")
            else [],
        )
        row["n_accounts"] = len(np.unique(ds.account[mask]))
        row["flips"] = int(flip[mask].sum())
        row["flip_rate"] = s.mean(flip, mask)
        row["L_only"] = s.mean(flip & (metrics["Lacc"] == 1), mask)
        row["O_only"] = s.mean(flip & (metrics["Oacc"] == 1), mask)
        row["seed_delta"] = [
            s.mean(ranks["L" + k] - ranks["O" + k], mask) for k in e.ev.SEEDS
        ]
    for mode, key in (("full", "all"), ("dan", "near")):
        for k in ARMS:
            np.testing.assert_allclose(
                out[key if key == "near" else mode]["metrics"][k + "acc"],
                ref["modes"][mode]["metrics"]["ensemble"][key]["metrics"][k + ".acc"],
                atol=1e-11,
                rtol=0,
            )
    return out


def repeat(s):
    ds = s.ds
    filt = [("player_id", "in", ds.rows.player_id_base.unique().tolist())]
    times = pd.read_parquet(gap.RAW, columns=["player_id", "timestamp"], filters=filt)
    start = times.groupby("player_id").timestamp.min()
    del times
    p = pd.read_parquet(
        gap.RAW,
        columns=["player_id", "beatmap_id", "timestamp", "loss"],
        filters=filt + [("beatmap_id", "in", ds.ids)],
    )
    p["player_seg"] = (
        (p.timestamp - p.player_id.map(start)) // pd.Timedelta(days=180)
    ).astype("int32")
    p.rename(columns={"player_id": "player_id_base"}, inplace=True)
    p = p.merge(
        ds.rows[gap.KEY + ["n_plays", "loss"]].rename(columns={"loss": "best"}),
        on=gap.KEY,
        validate="many_to_one",
    ).sort_values(gap.KEY + ["timestamp"])
    g = p.groupby(gap.KEY, sort=False)
    np.testing.assert_array_equal(g.loss.transform("size"), p.n_plays)
    np.testing.assert_array_equal(g.loss.transform("min"), p.best)
    assert len(g) == len(ds.rows)
    p["acc"] = 1.0 - np.exp(p.loss.astype(float))
    prev = g.acc.shift()
    p["delta"] = (p.acc - prev).abs() * 100
    p["logdelta"] = g.loss.diff().abs()
    p["dt"] = g.timestamp.diff().dt.total_seconds()
    p["top"] = (1.0 - np.exp(p.best.astype(float))) * 100
    p["avg"] = 50 * (p.acc + prev)
    f = s.features.copy()
    f["n"] = ds.rows.beatmap_id.value_counts()
    f["sd"] = np.exp(ds.rows.loss.astype(float)).groupby(ds.rows.beatmap_id).std() * 100
    out = dict(plays=len(p), corr=f.corr(numeric_only=True).u.to_dict())
    for name, mask in dict(
        day=p.dt.between(1, 86400),
        hour=p.dt.between(1, 3600),
        two=(p.n_plays == 2) & (p.dt > 0),
        day_mid=p.dt.between(1, 86400) & p.top.between(95.5, 97.5),
        day_avg=p.dt.between(1, 86400) & p.avg.between(95.5, 97.5),
    ).items():
        r = p[mask].groupby(gap.KEY, sort=False).delta.mean().reset_index()
        by = r.groupby("beatmap_id").delta
        a = f.copy()
        a["delta"], a["count"] = by.mean(), by.size()
        a = a[a["count"] >= 20].copy()
        if len(a) < 10:
            continue
        logavg = (
            p[mask]
            .groupby(gap.KEY, sort=False)
            .logdelta.mean()
            .groupby("beatmap_id")
            .mean()
            .loc[a.index]
        )
        out[name] = dict(
            records=len(r),
            logdiff=a.u.corr(logavg),
            charts=len(a),
            corr=a.u.corr(a.delta),
            rank=a.u.corr(a.delta, method="spearman"),
            sd=a.u.corr(a.sd),
            sd_rank=a.u.corr(a.sd, method="spearman"),
            low=a[a.u < -0.5].delta.mean(),
            high=a[a.u > -0.3].delta.mean(),
            low_n=int((a.u < -0.5).sum()),
            high_n=int((a.u > -0.3).sum()),
        )
    return out


def scale_probe(v, t):
    # Fit symmetric temperature corrections to Ld on validation only, never change order.
    p = e.read(OUT / "val_fit.json")["modes"]["full"]["members"]["ensemble"][
        "parameters"
    ]["Ld"]

    def design(s):
        a, b, f = s.a, s.b, s.features
        x = {"bias": np.ones(len(a)), "u": s.logt + 0.5}
        for k in [
            "d",
            "seconds",
            "nps",
            "od",
            "ln_fraction",
            "chord_fraction",
            "peak16_to_mean",
        ]:
            val = f[k].to_numpy()
            if k in ("seconds", "nps", "peak16_to_mean"):
                val = np.log(val)
            if k == "d":
                for c in (-4, -2, 0, 2, 4, 6):
                    x[f"d{c}"] = (
                        np.maximum(val[a] - c, 0) + np.maximum(val[b] - c, 0)
                    ) / 4
            x[k] = (val[a] + val[b]) / 2
            x[k + "gap"] = np.abs(val[b] - val[a])
        return x

    def logit(diff, raw):
        q = np.clip(raw, -3, 3)
        x = p["beta"] * diff * np.exp(q)
        den = 1 + (p["a"] / 8 + p["c"]) * np.abs(x)
        z = p["a"] * x / den
        return z, (z / den) * (np.abs(raw) < 3)

    a, b = design(v), design(t)
    cols = [k for k in a if k != "u"]
    preds, params = {}, {}
    for key, names in {
        "d": [k for k in cols if k == "bias" or k.startswith("d")],
        "meta": cols,
        "meta_u": cols + ["u"],
    }.items():
        X = np.column_stack([a[k] for k in names])
        mu, sd = X.mean(0), X.std(0)
        mu[0], sd[0] = 0.0, 1.0
        X = (X - mu) / sd
        w = v.w / v.w.sum()

        def obj(theta):
            z, dz = logit(v.x, X @ theta)
            return w @ loss(v.ds.y, z) + 0.0005 * (theta @ theta), X.T @ (
                w * (expit(z) - v.ds.y) * dz
            ) + 0.001 * theta

        sol = minimize(
            obj, np.zeros(len(names)), jac=True, method="L-BFGS-B", tol=1e-11
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        params[key] = dict(
            names=names, theta=sol.x.tolist(), mu=mu.tolist(), sd=sd.tolist()
        )
        Xt = (np.column_stack([b[k] for k in names]) - mu) / sd
        z, _ = logit(t.x, Xt @ sol.x)
        preds[key] = loss(t.ds.y, z)
    for key in ("Ld", "L"):
        params0 = e.read(OUT / "val_fit.json")["modes"]["full"]["members"]["ensemble"][
            "parameters"
        ][key]
        z = e.budget.ha.predict(
            e.ev.oriented(t.ds, t.scores[key]["ensemble"]), params0
        )["sat"]
        preds[key] = loss(t.ds.y, z)
        preds[key + "conf"] = expit(abs(z))
    preds["acc"] = ((np.sign(t.x) + 1) / 2 == t.ds.y).astype(float)
    out = dict(
        fits=params,
        full=t.paired(t.all, preds, [("meta_u", "meta"), ("L", "meta"), ("L", "d")]),
    )
    high = np.maximum(t.u[t.a], t.u[t.b]) > -0.3
    low = np.maximum(t.u[t.a], t.u[t.b]) < -0.5

    def bands(s):
        u_max = np.maximum(s.u[s.a], s.u[s.b])
        return dict(
            high=u_max > -0.3, low=u_max < -0.5, mid=(u_max >= -0.5) & (u_max <= -0.3)
        )

    params["by_u"] = {}
    preds["by_u"] = np.zeros_like(t.x)
    for k, m in bands(v).items():
        par = e.budget.fit(v.ds, v.x, m)
        params["by_u"][k] = dict(n=int(m.sum()), **par)
        h = bands(t)[k]
        preds["by_u"][h] = loss(t.ds.y[h], e.budget.ha.predict(t.x[h], par)["sat"])
    out["temperature"] = t.paired(t.all, preds, [("by_u", "Ld"), ("L", "by_u")])
    out["cells"] = {}
    for name, g in dict(high=high, low=low, mid=~(high | low)).items():
        for tag, m in dict(
            all=t.all,
            near=t.near,
            gap1=(abs(t.x) >= 0.75) & (abs(t.x) < 1.25),
            gap2=(abs(t.x) >= 1.75) & (abs(t.x) < 2.25),
        ).items():
            out["cells"][name + "_" + tag] = t.paired(g & m, dict(preds, gap=abs(t.x)))
    return out


def target_probe(v, t):
    # Use the frozen L logits. Fit a temperature, with or without an antisymmetric shift.
    out = {}
    for acc in (0.93, 0.95, 0.965, 0.98, 0.99):
        for width in (None, 0.01):
            if acc == 0.99 and width:
                continue
            m = v.band(acc, width)
            h = t.band(acc, width)
            par = e.budget.fit(v.ds, v.x * np.exp(-v.logt), m)

            def logits(s, g, mask):
                return e.budget.ha.predict(
                    (s.x[mask] + g * s.du[mask]) * np.exp(-s.logt[mask]), par
                )["sat"]

            def obj(param):
                z = logits(v, param[0], m)
                return (
                    np.average(loss(v.ds.y[m], z), weights=v.w[m])
                    + 0.0005 * param[0] ** 2
                )

            sol = minimize(obj, [0.0], bounds=[(-3, 3)], method="L-BFGS-B", tol=1e-11)
            if not sol.success:
                raise ValueError(sol.message)
            g = sol.x[0]
            data = {}
            for name, b in (("base", 0.0), ("shift", g)):
                z = logits(t, b, t.all)
                data[name] = loss(t.ds.y, z)
                data[name + "acc"] = ((np.sign(z) + 1) / 2 == t.ds.y).astype(float)
            key = str(acc) + ("_near" if width else "")
            out[key] = dict(
                gamma=g,
                gamma95=gamma_sensitivity(v, m, logits),
                cal=par,
                val_pairs=int(m.sum()),
                **t.paired(h, data, [("shift", "base"), ("shiftacc", "baseacc")]),
            )
    return out


def match(t, low, high, keep, resample):
    # Fix BOTH charts. Compare which chart has worse ACC at low vs high level.
    assert not (low & high).any()
    i = np.where(keep & (low | high))[0]
    key = np.minimum(t.a, t.b) * len(t.d) + np.maximum(t.a, t.b)
    keys, ix = np.unique(key[i], return_inverse=True)
    y = 0.5 + np.sign(t.du[i]) * (t.ds.y[i] - 0.5)
    weights = t.w[i]

    def sums(w):
        return np.bincount(ix, weights=w, minlength=len(keys))

    w0, w1 = weights * low[i], weights * high[i]
    n0, n1 = sums(w0), sums(w1)
    mass = np.minimum(n0, n1)
    m = mass > 0
    rates = [sums(y * w)[m] / n[m] for w, n in [(w0, n0), (w1, n1)]]
    report = {}
    for name, w in [("overlap", mass[m]), ("equal", np.ones(m.sum()))]:
        lower, h = [np.average(r, weights=w) for r in rates]
        ch = rates[1] - rates[0]
        loo = e.budget.ha.study.leave_family(
            t.family[keys[m] // len(t.d)],
            t.family[keys[m] % len(t.d)],
            w,
            dict(change=ch, zero=ch * 0),
            [("change", "zero")],
        )
        report[name] = dict(low=lower, high=h, delta=h - lower, leave=loo)
    if resample:
        code = np.unique(t.ds.account[i], return_inverse=True)[1]
        rng = np.random.default_rng(20261219)
        draws = []
        for _ in range(1000):
            # Bayesian bootstrap of accounts. Rematch weights for every draw.
            z = rng.exponential(size=code.max() + 1)[code]
            a, b = sums(z * w0)[m], sums(z * w1)[m]
            draws.append(
                np.average(
                    sums(y * z * w1)[m] / b - sums(y * z * w0)[m] / a,
                    weights=np.minimum(a, b),
                )
            )
        report["bayes95"] = np.quantile(draws, [0.025, 0.975]).tolist()
    return dict(pairs=int(m.sum()), observations=int(m[ix].sum()), **report)


def mechanism(v, t):
    # Independent proxy using all other records in the same segment. No target ACC used.
    idx = v.ds.rows.beatmap_id.map(v.ds.pos).to_numpy()
    r = v.ds.rows.assign(d=v.d[idx])
    z = r[["loss", "d"]] - r.groupby("player_id")[["loss", "d"]].transform("mean")
    slope = (z.d @ z.loss) / (z.d @ z.d)
    rows = t.ds.rows
    loss0 = rows.loss.to_numpy(float)
    idx = rows.beatmap_id.map(t.ds.pos).to_numpy()
    ability = t.d[idx] - (loss0 - np.log(0.035)) / slope
    grp = rows.assign(ability=ability).groupby("player_id", sort=False)
    i, j = np.concatenate(
        [
            ids[np.array(np.triu_indices(len(ids), 1))]
            for ids in grp.indices.values()
            if len(ids) > 1
        ],
        axis=1,
    )
    np.testing.assert_array_equal(idx[i], t.a)
    np.testing.assert_array_equal(idx[j], t.b)
    n = grp.loss.transform("size").to_numpy()[i] - 2
    other = (
        grp.ability.transform("sum").to_numpy()[i] - ability[i] - ability[j]
    ) / np.maximum(n, 1)
    relative = other - (t.d[t.a] + t.d[t.b]) / 2
    avg = 1 - (np.exp(t.hi) + np.exp(t.lo)) / 2
    out = dict(slope=slope)
    for key, lo, hi in [
        ("avg", avg < 0.965, avg >= 0.965),
        ("wide", avg < 0.955, avg >= 0.975),
        ("other", (n >= 3) & (relative < 0), (n >= 3) & (relative >= 0)),
        ("other5", (n >= 5) & (relative < 0), (n >= 5) & (relative >= 0)),
    ]:
        out[key] = {}
        for cut in (0.05, 0.2, 0.4):
            out[key][str(cut)] = match(
                t, lo, hi, (abs(t.x) < 1) & (abs(t.du) >= cut), cut == 0.2
            )
    # Same support for both stratifications. Keep >=3 other scores throughout.
    ok = (n >= 3) & (abs(t.x) < 1) & (abs(t.du) >= 0.2)
    pair = np.minimum(t.a, t.b) * len(t.d) + np.maximum(t.a, t.b)
    for m in [avg < 0.965, avg >= 0.965, relative < 0, relative >= 0]:
        ok &= np.isin(pair, np.unique(pair[ok & m]))
    out["common_avg"] = match(t, avg < 0.965, avg >= 0.965, ok, True)
    out["common_other"] = match(t, relative < 0, relative >= 0, ok, True)
    return out


def directions(t):
    x0 = e.ev.oriented(t.ds, t.scores["O"]["ensemble"])
    acc0 = ((1 + np.sign(x0)) / 2 == t.ds.y).astype(float)
    acc = ((1 + np.sign(t.x)) / 2 == t.ds.y).astype(float)
    data = dict(O=acc0, L=acc, flip=(acc != acc0).astype(float))
    high = np.maximum(t.u[t.a], t.u[t.b]) > -0.3
    low = np.maximum(t.u[t.a], t.u[t.b]) < -0.5
    out = {}
    for tag, mask in dict(
        near=t.near,
        core=t.band(width=0.005),
        outer=t.near & ~t.band(width=0.005),
        full=t.all,
    ).items():
        out[tag] = {}
        for key, m in dict(
            high=high,
            low=low,
            mid=~(low | high),
            all=t.all,
            higher_u_harder=t.x * t.du > 0,
            higher_u_easier=t.x * t.du < 0,
        ).items():
            out[tag][key] = t.paired(mask & m, data, [("L", "O")])
    return out


def gamma_sensitivity(v, m, logits):
    # Refit gamma with validation account resampling and the link held fixed.
    ids = np.unique(v.ds.account[m], return_inverse=True)[1]
    w = v.w[m]
    mass = np.bincount(ids, weights=w)
    grid = np.arange(-3.0, 3.001, 0.025)
    curve = np.stack(
        [np.bincount(ids, weights=w * loss(v.ds.y[m], logits(v, g, m))) for g in grid],
        axis=1,
    )
    rng = np.random.default_rng(20261219)
    best = []
    n = len(mass)
    for _ in range(20):
        ix = rng.integers(n, size=(100, n)) + n * np.arange(100)[:, None]
        counts = (
            np.bincount(ix.ravel(), minlength=100 * n).reshape(100, n).astype(float)
        )
        cost = (counts @ curve) / (counts @ mass)[:, None] + 0.0005 * grid**2
        best.extend(grid[cost.argmin(axis=1)])
    return np.quantile(best, [0.025, 0.5, 0.975]).tolist()


def transfer(t, target):
    g = target["0.965_near"]["gamma"]
    data = {}
    o = e.ev.oriented(t.ds, t.scores["O"]["ensemble"])
    for k, x in (
        ("L", t.x),
        ("O", o),
        ("shift", t.x + g * t.du),
        ("dan_shift", t.x + target["0.965"]["gamma"] * t.du),
    ):
        data[k] = ((np.sign(x) + 1) / 2 == t.ds.y).astype(float)
    out = {}
    for name, m in dict(
        full=t.all,
        dan=t.dan,
        near=t.near,
        core=t.band(width=0.005),
        outer=t.near & ~t.band(width=0.005),
    ).items():
        out[name] = t.paired(
            m, data, [("shift", "L"), ("shift", "O"), ("dan_shift", "L")]
        )
    return out


def main():
    frames = e.p4.ChartCache().frames
    fit, ref = [e.read(OUT / f) for f in ("val_fit.json", "heldout.json")]
    if e.sha(OUT / "val_fit.json") != ref["val_fit_sha256"]:
        raise ValueError("Mismatched calibration")
    val, test = (Sample(part, frames) for part in ("val", "test"))
    out = dict(
        protocol=e.p4.PROTOCOL,
        heldout=e.sha(OUT / "heldout.json"),
        code=e.sha(__file__),
    )
    for sample, source in ((val, fit), (test, ref)):
        if sample.files != source["modes"]["full"]["files"]:
            raise ValueError("Different predictions")
        out[sample.ds.split] = ranking(sample, fit, source)
    e.ev.write(OUT / "ranking.json", out)
    target = target_probe(val, test)
    e.ev.write(OUT / "target.json", target)
    e.ev.write(OUT / "transfer.json", transfer(test, target))
    e.ev.write(OUT / "matched.json", mechanism(val, test))
    e.ev.write(OUT / "directions.json", directions(test))
    e.ev.write(OUT / "scale.json", scale_probe(val, test))
    e.ev.write(OUT / "repeat_plays.json", repeat(test))


if __name__ == "__main__":
    main()
