"""Can a frozen L threshold curve predict its independently learned u?

Fit only on validation charts, one vote per chart. Recalibrate pair NLL only
on validation comparisons. Fixed ridge and tree models, no test selection.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_curve_probe as probe  # noqa: E402

e = probe.e


def inputs(s):
    # Invertible representation of the 19 grid values: anchor and 18 secants.
    return dict(
        d=s.d[:, None],
        dk=np.column_stack([s.d, s.k]),
        curve=np.column_stack([s.d, -np.diff(s.roots, axis=0).T / np.diff(probe.GRID)]),
    )


def train(v):
    assert v.ds.split == "val"
    models = {}
    for name, x in inputs(v).items():
        models["ridge_" + name] = (
            name,
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(x, v.u),
        )
        models["trees_" + name] = (
            name,
            ExtraTreesRegressor(
                n_estimators=128, min_samples_leaf=8, random_state=20261219, n_jobs=1
            ).fit(x, v.u),
        )
    return models


def scales(s, models):
    xs = inputs(s)
    result = {"disabled": np.zeros_like(s.u), "native": s.u}
    for k, (name, model) in models.items():
        result[k] = np.clip(model.predict(xs[name]), -0.7, 0.7)
    return result


def gap(s, u):
    return e.ev.oriented(s.ds, (s.d, u))


def evaluate(t, test_u, params, mask):
    assert t.ds.split == "test"
    values = {}
    for k, u in test_u.items():
        z = e.budget.ha.predict(gap(t, u), params[k])["sat"]
        values[k] = probe.old.loss(t.ds.y, z)
    contrasts = [(a, b) for a in values for b in ("disabled", "native") if a != b]
    contrasts += [
        (m + "_curve", m + "_" + b) for m in ("trees", "ridge") for b in ("d", "dk")
    ]
    result = t.paired(mask, values, contrasts)
    m = result["metrics"]
    result["gain_share"] = {
        k: (m["disabled"] - a) / (m["disabled"] - m["native"]) for k, a in m.items()
    }
    return result


def main():
    frames = e.p4.ChartCache().frames
    v = probe.Sample("val", frames)
    models = train(v)
    vu = scales(v, models)
    params = {
        key: {k: e.budget.fit(v.ds, gap(v, u), mask) for k, u in vu.items()}
        for key, mask in (("full", v.all), ("dan", v.dan))
    }
    t = probe.Sample("test", frames)
    tu = scales(t, models)
    per_chart = {
        k: dict(
            pearson=np.corrcoef(t.u, u)[0, 1],
            spearman=spearmanr(t.u, u).statistic,
            rmse=np.mean((t.u - u) ** 2) ** 0.5,
            sd=u.std(),
            r2=1 - np.mean((t.u - u) ** 2) / t.u.var(),
        )
        for k, u in tu.items()
        if k != "disabled"
    }
    report = dict(
        script=e.sha(__file__),
        protocol=e.p4.PROTOCOL,
        parameters=params,
        chart_metrics=per_chart,
        validation_charts=len(v.d),
        test_charts=len(t.d),
        grid=probe.GRID,
        exports=[e.sha(probe.OUT / f"seed{i}.npz") for i in range(3)],
    )
    for key, mask in (("full", t.all), ("dan", t.dan)):
        r = report[key] = evaluate(t, tu, params[key], mask)
        prev = e.read(probe.OUT / "arms.json")["scores"][key]["metrics"]
        np.testing.assert_allclose(
            [r["metrics"]["native"], r["metrics"]["disabled"]],
            [prev["L"], prev["Ld"]],
            atol=1e-10,
            rtol=0.0,
        )
        print(key, r["metrics"], r["gain_share"], flush=True)
    print(per_chart)
    e.ev.write(probe.OUT / "u.json", report)


if __name__ == "__main__":
    main()
