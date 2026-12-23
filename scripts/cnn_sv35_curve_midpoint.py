"""Frozen L diagnostics. Separate predictions with/without the observed ACC midpoint."""

from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_curve_probe as c  # noqa: E402
from scripts.master_table_fixed180 import player_spearman  # noqa: E402

e, OUT, GRID = c.e, c.OUT, np.asarray(c.GRID)
LOSS0 = np.log(0.035)
EDGES = np.log(np.array([0.01, 0.02, 0.035, 0.05]))


def coord(loggap, anchor, power):
    return np.clip(anchor * np.exp(power * (loggap - LOSS0)), GRID[0], GRID[-1])


def interp(roots, idx, a):
    i = np.searchsorted(GRID, a).clip(1, len(GRID) - 1)
    f = (a - GRID[i - 1]) / (GRID[i] - GRID[i - 1])
    return roots[i - 1, idx] * (1 - f) + roots[i, idx] * f


def query(s, a):
    if np.ndim(a) == 0:
        return s.diff(interp(s.roots, np.arange(len(s.d)), a))
    return interp(s.roots, s.b, a) - interp(s.roots, s.a, a)


def mean_log(s):
    return 0.5 * (s.hi + s.lo)


def train_prior():
    # Distribution of the geometric-mean error, preserving record weights.
    rows = e.p4.load_records("train")
    edges = np.linspace(np.log(0.005) - 1e-6, np.log(0.1) + 1e-6, 129)
    counts = np.zeros(len(edges) - 1)
    pairs = 0
    loss = rows.loss.to_numpy(float)
    for ind in rows.groupby("player_id", sort=False).indices.values():
        if len(ind) < 2:
            continue
        i, j = np.triu_indices(len(ind), 1)
        x = loss[ind]
        code = np.searchsorted(edges, 0.5 * (x[i] + x[j])) - 1
        counts += np.bincount(code, minlength=len(counts)) * 2 / (len(ind) - 1)
        pairs += len(code)
    assert pairs == 4920549
    return 0.5 * (edges[:-1] + edges[1:]), counts / counts.sum()


def pooled(s, a, w):
    return w @ interp(s.roots, np.arange(len(s.d))[None, :], a[:, None])


def params(v, prior):
    if v.ds.split != "val":
        raise ValueError("Only validation may select or calibrate")
    fixed = e.read(OUT / "sweep.json")["table"]["None"]["chosen"]["a"]
    spec = e.read(OUT / "fit.json")
    prev = [spec["arms"]["smooth"]["a"], spec["smooth_power"]]

    def row(x, anchor, power):
        d = query(v, coord(x, anchor, power))
        p = c.fit(v, d, v.all)
        z = c.apply(v, d, p)
        return dict(
            anchor=anchor, power=power, val=v.mean(c.old.loss(v.ds.y, z), v.all)
        )

    def sweep(x):
        return [
            row(x, a, p)
            for a in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
            for p in (0.0, 0.25, 0.5, 0.7, 1.0)
        ]

    grid = sweep(mean_log(v))
    grid_am = sweep(np.logaddexp(v.lo, v.hi) - np.log(2))
    other = min(grid_am, key=lambda r: r["val"])
    best = min(grid, key=lambda r: r["val"])
    tuned = [best["anchor"], best["power"]]
    a = coord(prior[0], *prev)
    return dict(
        fixed=fixed,
        prev=prev,
        tuned=tuned,
        am_tuned=[other["anchor"], other["power"]],
        grid_am=grid_am,
        grid=grid,
        prior_a=a.tolist(),
        w=prior[1].tolist(),
    )


def root_scores(s, spec):
    return dict(
        L=s.d,
        fixed=interp(s.roots, np.arange(len(s.d)), spec["fixed"]),
        dan=s.roots[c.GRID.index(0.6)],
        integral=pooled(s, np.asarray(spec["prior_a"]), np.asarray(spec["w"])),
    )


def gaps(s, spec):
    for name, d in root_scores(s, spec).items():
        yield name, s.diff(d) * s.inv
    x = mean_log(s)
    aa = coord(x, *spec["prev"])
    yield "gm", query(s, aa) * s.inv
    yield "gm_d", query(s, aa)
    yield "square", query(s, coord(x, 0.6, 0.5)) * s.inv
    yield "tuned", query(s, coord(x, *spec["tuned"])) * s.inv
    yield (
        "am",
        query(s, coord(np.logaddexp(s.lo, s.hi) - np.log(2.0), *spec["prev"])) * s.inv,
    )
    yield (
        "am_tuned",
        query(s, coord(np.logaddexp(s.lo, s.hi) - np.log(2.0), *spec["am_tuned"]))
        * s.inv,
    )
    yield "tangent", (s.x - 2 * np.log(aa / 0.4) * s.diff(s.k)) * s.inv


def fit(v, spec):
    if v.ds.split != "val":
        raise ValueError(v.ds.split)
    fits = {}
    bins = np.searchsorted(EDGES, mean_log(v))
    for key, d in gaps(v, spec):
        fits[key] = e.budget.fit(v.ds, d, v.all)
        if key in ("L", "dan", "gm", "gm_d", "tangent"):
            fits[key + "_dan"] = e.budget.fit(v.ds, d, v.dan)
        if key in ("fixed", "gm", "gm_d"):
            fits[key + "_bin"] = [
                e.budget.fit(v.ds, d, bins == j) for j in range(len(EDGES) + 1)
            ]
    return fits


def mix(s, spec):
    # Prior integral over conditional probabilities. Piecewise linear
    # interpolation of roots using 128 midpoint bins, streamed in pair batches.
    a = np.asarray(spec["prior_a"])
    w = np.asarray(spec["w"])
    r = interp(s.roots, np.arange(len(s.d))[None, :], a[:, None])
    p = spec["fits"]["gm"]
    out = np.zeros_like(s.x)
    for i in range(0, len(out), 8192):
        b = slice(i, i + 8192)
        x = (r[:, s.b[b]] - r[:, s.a[b]]) * s.inv[b]
        out[b] = logit(w @ expit(e.budget.ha.predict(x, p)["sat"]))
    return out


def scores(s, spec):
    bins = np.searchsorted(EDGES, mean_log(s))
    fits = spec["fits"]
    z = {}
    for name, d in gaps(s, spec):
        z[name] = e.budget.ha.predict(d, fits[name])["sat"]
        if name + "_bin" in fits:
            y = z[name + "_bin"] = np.zeros_like(d)
            for j, p in enumerate(fits[name + "_bin"]):
                y[bins == j] = e.budget.ha.predict(d[bins == j], p)["sat"]
    z["mixture"] = mix(s, spec)
    return z


def cycles(s, z):
    # Tournament is transitive iff outdegrees are all distinct (no tied predictions).
    groups = s.ds.rows.groupby("player_id", sort=False).indices
    total = cyclic = ties = 0
    start = 0
    for g in groups.values():
        n = len(g)
        stop = start + n * (n - 1) // 2
        if n >= 3:
            p = z[start:stop]
            if (p == 0).any():
                ties += 1
            else:
                a, b = np.triu_indices(n, 1)
                degree = np.bincount(np.where(p > 0, b, a), minlength=n)
                total += 1
                cyclic += int(len(np.unique(degree)) != n)
        start = stop
    assert start == len(z)
    return dict(n=total, cycles=cyclic, ties=ties)


def spearman(s, spec):
    # Same record-weighted mean as player_spearman, only periods with >=10 records.
    rows = s.ds.rows
    idx = rows.beatmap_id.map(s.ds.pos).to_numpy()
    loss = rows.loss.to_numpy(float)
    table = root_scores(s, spec)
    values = []
    for ix in rows.groupby("player_id", sort=False).indices.values():
        if len(ix) >= 10:
            x = rankdata(
                np.asarray([loss[ix]] + [d[idx[ix]] for d in table.values()]), axis=1
            )
            values.append([len(ix), *np.corrcoef(x)[0, 1:]])
    a = np.array(values)
    out = dict(
        periods=len(a),
        scores=dict(zip(table, np.average(a[:, 1:], weights=a[:, 0], axis=0))),
    )
    np.testing.assert_allclose(
        out["scores"]["L"], player_spearman(s.d, rows, s.ds.pos)[0], rtol=1e-10
    )
    return out


def main():
    frames = e.p4.ChartCache().frames
    v = c.Sample("val", frames)
    spec = params(v, train_prior())
    spec["fits"] = fit(v, spec)
    spec.update(source=e.sha(__file__), curve=e.sha(OUT / "fit.json"))
    e.ev.write(OUT / "midpoint_val.json", spec)
    print("Locked", spec["tuned"], flush=True)
    s = c.Sample("test", frames)
    z = scores(s, spec)
    out = dict(
        fit=e.sha(OUT / "midpoint_val.json"),
        spearman=spearman(s, spec),
        cycles={k: cycles(s, z[k]) for k in ("L", "gm", "tuned")},
    )
    print(out, flush=True)
    for group, m in dict(
        full=s.all, dan=s.dan, near=s.near, core=s.band(width=0.005)
    ).items():
        pairs = [
            ("gm", "L"),
            ("gm", "fixed"),
            ("gm", "am"),
            ("tuned", "gm"),
            ("tuned", "am_tuned"),
            ("gm", "gm_d"),
            ("gm_bin", "fixed_bin"),
            ("gm_bin", "gm"),
            ("integral", "L"),
            ("mixture", "L"),
            ("square", "gm"),
            ("tangent", "gm"),
            ("gm", "dan"),
        ]
        r = out[group] = s.contrast(m, z, pairs)
        print(group, r["metrics"], flush=True)
    ref = e.read(OUT / "arms.json")["scores"]["full"]["metrics"]
    for k in ("L", "dan"):
        np.testing.assert_allclose(
            out["full"]["metrics"][k],
            ref["L" if k == "L" else "curve"],
            atol=1e-10,
            rtol=0,
        )
    zd = {
        k: e.budget.ha.predict(d, spec["fits"][k + "_dan"])["sat"]
        for k, d in gaps(s, spec)
        if k + "_dan" in spec["fits"]
    }
    out["calibrated_dan"] = {
        key: s.contrast(m, zd, [("gm", "dan"), ("gm", "gm_d"), ("gm", "L")])
        for key, m in [("dan", s.dan), ("near", s.near), ("core", s.band(width=0.005))]
    }
    np.testing.assert_allclose(
        out["calibrated_dan"]["dan"]["metrics"]["dan"],
        e.read(OUT / "arms.json")["scores"]["dan"]["metrics"]["curve"],
        rtol=0.0,
        atol=1e-11,
    )
    out["by_gap"] = {}
    for gap in [1.25, 1.5, 2.0, 3.0, 4.0]:
        for tag, m in [
            ("le", s.hi - s.lo <= np.log(gap)),
            ("gt", s.hi - s.lo > np.log(gap)),
        ]:
            subset = {k: z[k] for k in ("L", "gm", "gm_bin", "fixed_bin")}
            out["by_gap"][tag + str(gap)] = s.contrast(
                m, subset, [("gm", "L"), ("gm_bin", "fixed_bin")]
            )
    e.ev.write(OUT / "midpoint.json", out)


if __name__ == "__main__":
    main()
