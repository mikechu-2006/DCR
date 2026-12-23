"""Frozen L: does a threshold curve help the 96.5% target in addition to u?"""

from copy import copy
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_mechanism as old  # noqa: E402
from scripts import cnn_sv35_curve_export as scan  # noqa: E402

e, OUT, GRID = old.e, scan.OUT, scan.GRID
Q0 = 0.965
TARGETS = (0.93, 0.95, Q0, 0.97, 0.98, 0.99)


class Sample(old.Sample):
    def __init__(self, part, frames):
        super().__init__(part, frames)
        curves = []
        for seed in range(3):
            with np.load(OUT / f"seed{seed}.npz") as f:
                assert (
                    int(f["seed"]) == seed
                    and str(f["model"]) == self.files["L"][str(seed)]["model"]
                )
                np.testing.assert_array_equal(f["grid"], GRID)
                np.testing.assert_array_equal(f[part + "_ids"], self.ds.ids)
                r = f[part].astype(float)
                np.testing.assert_array_equal(
                    r[:, scan.ANCHOR + 2], self.scores["L"][str(seed)][0]
                )
                assert (
                    np.isfinite(r).all()
                    and np.all(np.diff(r[:, 2:], axis=1) < 0)
                    and r[:, 0].min() >= 0.19999
                )
                curves.append(r)
        self.curves = np.array(curves)
        m = self.curves.mean(axis=0)
        self.k, self.active = m[:, :2].T
        self.roots = m[:, 2:].T
        np.testing.assert_array_equal(self.roots[scan.ANCHOR], self.d)
        self.inv = np.exp(-self.logt)

    def diff(self, x):
        return x[self.b] - x[self.a]

    def contrast(self, mask, preds, pairs):
        fields = {}
        for name, z in preds.items():
            fields[name] = old.loss(self.ds.y, z)
            fields[name + "_acc"] = ((1 + np.sign(z)) / 2 == self.ds.y).astype(float)
        return self.paired(
            mask, fields, pairs + [(a + "_acc", b + "_acc") for a, b in pairs]
        )

    def summary(self):
        fd = (
            0.2 * (self.roots[GRID.index(0.375)] - self.roots[GRID.index(0.425)]) / 0.05
        )
        k = self.k

        def pct(x):
            return np.quantile(x, [0.1, 0.5, 0.9]).tolist()

        def residual(x):
            return x - np.polyval(np.polyfit(self.d, x, 1), self.d)

        return dict(
            partial_u=np.corrcoef(residual(k), residual(self.u))[0, 1],
            k=pct(k),
            active=pct(self.active),
            full=float(np.mean(self.active == 1)),
            effective=pct(np.mean((0.2 / self.curves[:, :, 0]) ** 2, axis=0)),
            corr=np.corrcoef(self.curves[:, :, 0]).tolist(),
            u_pearson=np.corrcoef(k, self.u)[0, 1],
            u_rank=spearmanr(k, self.u).statistic,
            d_pearson=np.corrcoef(k, self.d)[0, 1],
            diff=pct(abs(fd - k) / k),
            chord=np.corrcoef(k, self.features.chord_fraction)[0, 1],
            duration=np.corrcoef(k, self.features.seconds)[0, 1],
        )


def fit(s, d, m):
    return e.budget.fit(s.ds, d * s.inv, m)


def apply(s, d, p):
    return e.budget.ha.predict(d * s.inv, p)["sat"]


def sweep(v):
    out = {}
    for q in (None, *TARGETS):
        m = v.all if q is None else v.band(q)
        rows = []
        for a, score in zip(GRID, v.roots):
            gap = v.diff(score)
            params = fit(v, gap, m)
            z = apply(v, gap, params)
            rows.append(
                dict(
                    a=a,
                    par=params,
                    nll=v.mean(old.loss(v.ds.y, z), m),
                    acc=v.mean((1 + np.sign(z)) / 2 == v.ds.y, m),
                )
            )
        out[str(q)] = dict(
            grid=rows,
            chosen=min(rows, key=lambda row: row["nll"]),
            best_acc=max(rows, key=lambda row: row["acc"]),
        )
    return out


def sweep_test(t, table):
    out = {}
    for q in (None, *TARGETS):
        row = table[str(q)]
        m = t.all if q is None else t.band(q)
        z = {}
        for name, r in [("L", row["grid"][scan.ANCHOR]), ("selected", row["chosen"])]:
            z[name] = apply(t, t.diff(t.roots[GRID.index(r["a"])]), r["par"])
        out[str(q)] = t.contrast(m, z, [("selected", "L")])
        if q == Q0:
            out["near"] = t.contrast(t.near, z, [("selected", "L")])
    return out


def design(v, table):
    """Fit a common positive scale and an optional signed u shift at fixed a."""
    if v.ds.split != "val":
        raise ValueError("Validation only")
    q_a = table[str(Q0)]["chosen"]["a"]
    q = np.array([0.93, 0.95, 0.97, 0.98, 0.99])
    # Smooth power law with no direct selection at Q0.
    thresholds = [table[str(round(float(i), 3))]["chosen"]["a"] for i in q]
    slope, alpha = np.polyfit(np.log((1 - q) / 0.035), np.log(thresholds), 1)
    arms = {}
    for name, a in (("L", 0.4), ("curve", q_a)):
        for group, mask in (("full", v.all), ("dan", v.dan), ("near", v.near)):
            d = v.diff(v.roots[GRID.index(a)])
            for use in (False, True):
                arm = name if use else name + "d"
                p = e.budget.fit(v.ds, d * v.inv if use else d, mask)
                arms.setdefault(arm, dict(a=a, use=use, gamma=0.0, params={}))[
                    "params"
                ][group] = p
        for tag, mask in [("U", v.dan), ("Ulocal", v.near)]:
            params = arms[name]["params"]["dan" if tag == "U" else "near"]

            def objective(g):
                z = apply(v, d + g * v.du, params)
                return v.mean(old.loss(v.ds.y, z), mask) + 0.0005 * g**2

            sol = minimize_scalar(
                objective, bounds=(-3.0, 3.0), method="bounded", options={"xatol": 1e-8}
            )
            if not sol.success:
                raise RuntimeError(sol.message)
            arms[name + tag] = dict(a=a, use=True, gamma=float(sol.x), params={})
    arms["smooth"] = dict(a=float(np.exp(alpha)), use=True, gamma=0.0, params={})
    arms["tangent"] = dict(a=q_a, use=True, gamma=0.0, params={})
    for name, arm in arms.items():
        if not arm["params"]:
            d = readout(v, name, arm)
            arm["params"] = {
                k: fit(v, d, m)
                for k, m in [("full", v.all), ("dan", v.dan), ("near", v.near)]
            }
    return dict(arms=arms, smooth_power=slope)


def readout(s, name, arm):
    a = arm["a"]
    if name == "tangent":
        return s.x - 2 * np.log(a / 0.4) * s.diff(s.k)
    if name == "smooth":
        i = np.searchsorted(GRID, a)
        if i == 0 or i >= len(GRID):
            raise ValueError(a)
        frac = (a - GRID[i - 1]) / (GRID[i] - GRID[i - 1])
        root = (1 - frac) * s.roots[i - 1] + frac * s.roots[i]
    else:
        root = s.roots[GRID.index(a)]
    return s.diff(root) + arm["gamma"] * s.du


def report(t, arms):
    pairs = [
        ("curve", "L"),
        ("curve", "curved"),
        ("curved", "Ld"),
        ("LU", "L"),
        ("curveU", "curve"),
        ("curveU", "LU"),
        ("curveU", "L"),
        ("curveUlocal", "curve"),
        ("curveUlocal", "L"),
        ("LUlocal", "L"),
        ("smooth", "L"),
        ("tangent", "L"),
        ("tangent", "curve"),
    ]
    out = {}
    for name, mask, key in [
        ("full", t.all, "full"),
        ("dan", t.dan, "dan"),
        ("near", t.near, "dan"),
        ("core", t.band(width=0.005), "dan"),
        ("near_cal", t.near, "near"),
    ]:
        z = {}
        for model, arm in arms.items():
            d = readout(t, model, arm)
            z[model] = e.budget.ha.predict(
                d * t.inv if arm["use"] else d, arm["params"][key]
            )["sat"]
        out[name] = t.contrast(mask, z, pairs)
    return out


def seed_check(v, t):
    out = {}
    for i in range(3):

        def gap(s, a):
            c = s.curves[i, :, GRID.index(a) + 2]
            return s.diff(c) * np.exp(
                -0.5
                * (
                    np.logaddexp(
                        2 * s.scores["L"][str(i)][1, s.a],
                        2 * s.scores["L"][str(i)][1, s.b],
                    )
                    - np.log(2)
                )
            )

        def params(m, a):
            return e.budget.fit(v.ds, gap(v, a), m)

        selected = {}
        for q in (0.95, Q0, 0.98, 0.99):
            mask = v.band(q)

            def cost(a):
                z = e.budget.ha.predict(gap(v, a), params(mask, a))["sat"]
                return v.mean(old.loss(v.ds.y, z), mask)

            selected[str(q)] = min(GRID, key=cost)
        out[str(i)] = dict(selected=selected)
        for name, m in [("full", t.all), ("dan", t.dan), ("near", t.near)]:
            z = {}
            for key, a in [("L", 0.4), ("curve", 0.6)]:
                z[key] = e.budget.ha.predict(
                    gap(t, a), params(v.all if name == "full" else v.dan, a)
                )["sat"]
            out[str(i)][name] = dict(
                delta=t.mean(
                    old.loss(t.ds.y, z["curve"]) - old.loss(t.ds.y, z["L"]), m
                ),
                acc=t.mean((np.sign(z["curve"]) - np.sign(z["L"])) * (t.ds.y - 0.5), m),
            )
    return out


def temp(v, t):
    """Does marginalizing over an unobserved common target help full NLL?

    Compare equal-size nonnegative additions to pair scale squared. The
    endpoint control deliberately keeps the same K values without cancellation.
    """
    if v.ds.split != "val":
        raise ValueError("Validation only")

    def variables(s):
        k = s.k
        return dict(delta=s.diff(k) ** 2, sum=k[s.a] ** 2 + k[s.b] ** 2, udelta=s.du**2)

    par = fit(v, v.x, v.all)
    params = {}
    z = dict(L=apply(t, t.x, par))
    for mode, f in variables(v).items():
        g = variables(t)[mode]

        def value(s, x, q):
            return s.x / np.sqrt(np.exp(2 * s.logt) + q * x)

        def obj(q):
            x = value(v, f, q)
            p = e.budget.fit(v.ds, x, v.all)
            z = e.budget.ha.predict(x, p)["sat"]
            return v.mean(old.loss(v.ds.y, z), v.all)

        sol = minimize_scalar(
            obj, method="bounded", bounds=(0.0, 4.0), options={"xatol": 1e-5}
        )
        if not sol.success:
            raise ValueError(sol.message)
        q = float(sol.x) if sol.fun < obj(0) else 0.0
        p = e.budget.fit(v.ds, value(v, f, q), v.all)
        params[mode] = dict(lam=q, par=p, change=obj(q) - obj(0))
        z[mode] = e.budget.ha.predict(value(t, g, q), p)["sat"]
    return dict(fit=params, test=t.contrast(t.all, z, [(x, "L") for x in params]))


def validate(v):
    """Choose a by validation NLL while holding out both chart-family folds."""
    if v.ds.split != "val":
        raise ValueError("Validation only")
    out = {}
    fields = {}
    selected = []
    for key, train, held in e.budget.cv.family_folds(v.ds, v.family):
        train = train[v.dan[train]]
        held = held[v.dan[held]]

        def candidate(d):
            x = d * v.inv
            params = e.budget.fit(v.ds, x, train)
            z = e.budget.ha.predict(x, params)["sat"]
            return np.average(old.loss(v.ds.y[train], z[train]), weights=v.w[train]), z

        rows = [candidate(v.diff(score)) for score in v.roots]
        best = int(np.argmin([x[0] for x in rows]))
        selected.append(GRID[best])
        for name, i in [
            ("L", scan.ANCHOR),
            ("selected", best),
            ("curve", GRID.index(0.6)),
        ]:
            if name not in fields:
                fields[name] = np.full_like(v.x, np.nan)
            fields[name][held] = rows[i][1][held]
    for k, z in fields.items():
        if not np.isfinite(z[v.dan]).all():
            raise ValueError(k)
        z[~v.dan] = 0.0  # Outside every evaluation mask, avoid NaN arithmetic.
    out["chosen"] = selected
    for name, mask in [("dan", v.dan), ("near", v.near), ("core", v.band(width=0.005))]:
        out[name] = v.contrast(mask, fields, [("selected", "L"), ("curve", "L")])
    return out


def explain(v, t, spec):
    arms = spec["arms"]
    g = {}
    a = arms["curve"]["a"]
    for key, m in [("dan", v.dan), ("near", v.near)]:
        p = arms["curve"]["params"][key]

        def logits(s, coefficient, mask):
            gap = s.diff(s.roots[GRID.index(a)])
            return apply(s, gap + coefficient * s.du, p)[mask]

        g[key] = old.gamma_sensitivity(v, m, logits)
    x = t.x
    y = readout(t, "curve", arms["curve"])
    o = e.ev.oriented(t.ds, t.scores["O"]["ensemble"])
    metrics = {}
    for name, gap in dict(
        L=x,
        O=o,
        curve=y,
        tangent=readout(t, "tangent", arms["tangent"]),
        combined=readout(t, "curveUlocal", arms["curveUlocal"]),
    ).items():
        metrics[name] = ((np.sign(gap) + 1) / 2 == t.ds.y).astype(float)
    metrics["changed"] = (np.sign(x) != np.sign(y)).astype(float)
    metrics["disagree"] = (metrics["curve"] != metrics["tangent"]).astype(float)
    metrics["K_decrease"] = (np.sign(x) * t.diff(t.k) > 0).astype(float)
    out = {"gamma95": g}
    # Reuse the previous matched-pair calculation with the direction of the
    # selected score replacing the sign of delta-u. Only strict flips enter.
    aligned = copy(t)
    aligned.du = y
    out["matched"] = {}
    for lo, hi in ((0.95, 0.99), (0.95, Q0), (Q0, 0.99)):
        low, high = t.band(lo), t.band(hi)
        out["matched"][f"{lo}-{hi}"] = old.match(
            aligned, low & ~high, high & ~low, x * y < 0, True
        )

    pairs = [("combined", "O"), ("curve", "O"), ("curve", "L")]
    for k, m in [
        ("full", t.all),
        ("dan", t.dan),
        ("near", t.near),
        ("core", t.band(width=0.005)),
        ("95", t.band(0.95)),
        ("99", t.band(0.99)),
    ]:
        out[k] = dict(
            all=t.paired(m, metrics, pairs),
            flipped=t.paired(m & (x * y < 0), metrics, [("curve", "L")]),
        )
    return out


def main():
    frames = e.p4.ChartCache().frames
    v = Sample("val", frames)
    table = sweep(v)
    e.ev.write(OUT / "sweep.json", dict(val=v.summary(), table=table))
    for q, r in table.items():
        print(
            q,
            r["chosen"]["a"],
            r["best_acc"]["a"],
            r["chosen"]["nll"] - r["grid"][scan.ANCHOR]["nll"],
            flush=True,
        )
    e.ev.write(OUT / "oof.json", validate(v))
    spec = design(v, table)
    spec.update(
        code=e.sha(__file__), exports=[e.sha(OUT / f"seed{i}.npz") for i in range(3)]
    )
    e.ev.write(OUT / "fit.json", spec)
    t = Sample("test", frames)
    print(v.summary(), t.summary(), flush=True)
    e.ev.write(OUT / "explain.json", explain(v, t, spec))
    scores = report(t, spec["arms"])
    e.ev.write(OUT / "arms.json", dict(fit=e.sha(OUT / "fit.json"), scores=scores))
    e.ev.write(OUT / "seeds.json", seed_check(v, t))
    e.ev.write(OUT / "temp.json", temp(v, t))
    out = sweep_test(t, table)
    e.ev.write(OUT / "sweep_test.json", dict(test=t.summary(), scores=out))


if __name__ == "__main__":
    main()
