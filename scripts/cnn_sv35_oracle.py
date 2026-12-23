"""Test-only per-chart Bradley–Terry infimum and duration weighting diagnostics.

No test-fitted scores or slopes are exported for use as model features.  The
full record-weighted objective matches the official SV35 loss exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4  # noqa: E402
from scripts import cnn_sv35_length as length  # noqa: E402
from scripts.master_table_fixed180 import chart_nll, fit_beta  # noqa: E402

ROOT = length.ROOT
OUT = ROOT / "oracle"
MODELS = (*length.ARMS, *length.REFERENCES)
FLANDRE = 5058169


def fit_chart_constants(n, a, b, y, w):
    """One unconstrained score per chart. Return individual limiting losses.

    A directed edge goes from the observed easier to the harder chart.
    Between strongly connected components an increasing offset in topological
    order drives all such losses to zero. Keep those pairs in the denominator.
    Within components use a diagonal change of coordinates for rare charts.
    """
    if (
        not len(w)
        or not np.isfinite(w).all()
        or not (w > 0).all()
        or not np.isin(y, [0.0, 0.5, 1.0]).all()
        or (a == b).any()
    ):
        raise ValueError("Invalid Bradley-Terry data")
    total = w.sum()
    graph = coo_matrix(
        (np.r_[w * y, w * (1 - y)], (np.r_[a, b], np.r_[b, a])), shape=(n, n)
    ).tocsr()
    graph.eliminate_zeros()
    _, label = connected_components(graph, directed=True, connection="strong")
    boundary = label[a] != label[b]
    i, j = graph.nonzero()
    keep = label[i] == label[j]
    i, j = i[keep], j[keep]
    mass = graph.data[keep]
    degree = np.bincount(i, weights=mass, minlength=n) + np.bincount(
        j, weights=mass, minlength=n
    )
    scale = np.sqrt(np.where(degree > 0, degree, 1.0))

    def objective(u):
        h = u / scale
        z = h[i] - h[j]
        coeff = mass * expit(z)
        grad = np.bincount(i, weights=coeff, minlength=n) - np.bincount(
            j, weights=coeff, minlength=n
        )
        return mass @ np.logaddexp(0.0, z), grad / scale

    opt = minimize(
        objective,
        np.zeros(n),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=2e-15, gtol=1e-9, maxiter=1500, maxls=50),
    )
    if not opt.success:
        raise ValueError(opt.message)
    score = opt.x / scale
    z = score[b] - score[a]
    loss = np.where(
        boundary, 0.0, y * np.logaddexp(0.0, -z) + (1 - y) * np.logaddexp(0.0, z)
    )
    acc = np.where(boundary, True, (np.sign(z) + 1) / 2 == y)
    used = np.union1d(a, b)
    residual = float(np.max(np.abs(opt.jac * scale)) / total)
    if residual > 1e-7 or not np.isclose(
        loss @ w / total, opt.fun / total, atol=1e-12, rtol=0
    ):
        raise ValueError("Oracle convergence or scoring mismatch")
    info = dict(
        charts=int(len(used)),
        isolated=int(n - len(used)),
        components=int(len(np.unique(label[used]))),
        separated_pairs=int(boundary.sum()),
        separated_mass=float(w[boundary].sum() / total),
        iterations=int(opt.nit),
        grad_max=residual,
        nll=float(loss @ w / total),
        direction=float(np.average(acc, weights=w)),
    )
    return loss, info


def endpoint_weights(first, second):
    """Each participating endpoint contributes its mean loss exactly once."""
    degree = np.bincount(np.r_[first, second])
    left = 1.0 / degree[first]
    right = 1.0 / degree[second]
    np.testing.assert_allclose(
        (left + right).sum(), np.count_nonzero(degree), rtol=1e-12
    )
    return left, right


def record_indices(ds):
    """Map every pair back to two distinct (period, chart) records."""
    left, right = [], []
    for idx in ds.rows.groupby("player_id", sort=False).indices.values():
        if len(idx) > 1:
            i, j = np.triu_indices(len(idx), 1)
            left.append(idx[i])
            right.append(idx[j])
    r, s = np.concatenate(left), np.concatenate(right)
    bids = ds.rows.beatmap_id.map(ds.pos).to_numpy()
    np.testing.assert_array_equal(bids[r], ds.ia)
    np.testing.assert_array_equal(bids[s], ds.ib)
    x, y = endpoint_weights(r, s)
    np.testing.assert_allclose(x + y, ds.weight, rtol=1e-13)
    return r, s


def group_weights(ds, rec, selected):
    a, b = ds.ia[selected], ds.ib[selected]
    r, s = (v[selected] for v in rec)
    fixed = ds.weight[selected] / 2
    mass = np.bincount(np.r_[a, b], weights=np.r_[fixed, fixed])
    return {
        "record": (fixed, fixed),
        "group_record": endpoint_weights(r, s),
        "chart_of_records": (fixed / mass[a], fixed / mass[b]),
        "chart": endpoint_weights(a, b),
        "pair": (np.ones(len(a)) * 0.5,) * 2,
    }


def equal_chart_controls(val, test, data, ref, masks, losses):
    """Separate reweighting charts from reweighting their opponents and recalibration."""
    from dcr.cnn_history_eval import EvalSet, development_rows

    dcr_path = ROOT / "reference/val_dcr.csv"
    if p4.history._sha256(dcr_path) != ref["audit"]["outputs"]["val_dcr.csv"]:
        raise ValueError("Changed original DCR validation scores")
    legacy = pd.read_csv(
        dcr_path, index_col=0, float_precision="round_trip"
    ).DCR.to_dict()
    rows = development_rows(legacy=True)
    dcr_val = EvalSet(rows.loc[rows.beatmap_id.isin(legacy)], "val")
    if len(dcr_val.y) != ref["full"]["validation_pairs"]["DCR"]:
        raise ValueError("Wrong DCR calibration pairs")
    fitted = {}
    models = ("DCR", "H60_0", "H60_1", "H60_2")
    for key in models:
        ds, scores = (dcr_val, legacy) if key == "DCR" else (val, data["val"][key])
        left, right = endpoint_weights(ds.ia, ds.ib)
        beta = fit_beta(ds.vector(scores), ds.ia, ds.ib, ds.y, left + right)
        fitted[key] = test.losses(test.vector(data["test"][key]), beta)
    delta = sum(fitted[k] for k in models[1:]) / 3 - fitted["DCR"]
    records = []
    for group in ("all", "LL"):
        m = masks[group]
        a, b = test.ia[m], test.ib[m]
        degree = np.bincount(np.r_[a, b], minlength=len(test.ids))

        def means(values):
            totals = np.bincount(
                np.r_[a, b], weights=np.tile(values[m], 2), minlength=len(degree)
            )
            return totals / np.maximum(degree, 1)

        gap = means(losses["H60"] - losses["DCR"])
        adjusted = means(delta)
        total = int((degree > 0).sum())
        for count, mask in (
            ("all", degree > 0),
            ("1-99", (degree > 0) & (degree < 100)),
            ("100+", degree >= 100),
        ):
            records.append(
                dict(
                    group=group,
                    pairs_per_chart=count,
                    charts=int(mask.sum()),
                    share_H60_lower=float((gap[mask] < 0).mean()),
                    delta=float(gap[mask].mean()),
                    contribution=float(gap[mask].sum() / total),
                    delta_chart_calibrated=float(adjusted[mask].mean()),
                    contribution_chart_calibrated=float(adjusted[mask].sum() / total),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "chart_support.csv", index=False)


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    test = p4.evaluation("test")
    val = p4.evaluation("val")
    frames = p4.ChartCache().frames
    masks = length.duration_masks(test, [frames[i] for i in test.ids])
    data, ref, _ = length.load_scores(
        ROOT, length.ARMS, length.SEEDS, val, test, frames
    )
    losses, calibration = length.calibrated_losses(
        val, test, data, ref["full"]["scales"], length.ARMS, length.SEEDS
    )
    equal_chart_controls(val, test, data, ref, masks, losses)
    old = json.loads((ROOT / "analysis/summary.json").read_text())["full"]["groups"]
    n, a, b, y, w = len(test.ids), test.ia, test.ib, test.y, test.weight
    rec = record_indices(test)
    chart = test.pos[FLANDRE]
    loss, info = fit_chart_constants(n, a, b, y, w)
    print("Global", info, flush=True)
    dan = p4.evaluation("test", dan=True)
    _, dan_info = fit_chart_constants(len(dan.ids), dan.ia, dan.ib, dan.y, dan.weight)
    slopes = {}
    for k in data["test"]:
        d = test.vector(data["test"][k])
        beta = fit_beta(d, a, b, y, w)
        slopes[k] = dict(
            official_beta=calibration[k]["beta"],
            official_nll=float(np.average(losses[k], weights=w)),
            test_beta=beta,
            test_nll=float(np.average(test.losses(d, beta), weights=w)),
        )
    table = []
    minima = {}
    for group in ("all", *length.CELLS, "any_short", "both_long"):
        m = masks[group]
        ia, ib, target = a[m], b[m], y[m]
        incident = (ia == chart) | (ib == chart)
        u, v = (idx[m] for idx in rec)
        records = np.union1d(u[ia == chart], v[ib == chart])
        for kind, (left, right) in group_weights(test, rec, m).items():
            weight = left + right
            scores = {
                name: float(np.average(losses[name][m], weights=weight))
                for name in MODELS
            }
            if kind == "record":
                for name in MODELS:
                    np.testing.assert_allclose(
                        scores[name], old[group]["nll"][name], atol=1e-12, rtol=0
                    )
            if kind == "chart":
                official = chart_nll(
                    test.vector(data["test"]["DCR"]),
                    ia,
                    ib,
                    target,
                    calibration["DCR"]["beta"],
                    n,
                )
                np.testing.assert_allclose(official, scores["DCR"], atol=1e-12, rtol=0)
            if kind == "record" or (
                kind in ("chart", "group_record") and group in ("all", "LL")
            ):
                if group == "all" and kind in ("group_record", "record"):
                    fit = info
                else:
                    _, fit = fit_chart_constants(n, ia, ib, target, weight)
                minima[f"{kind}_{group}"] = fit
                local = fit["nll"]
                if (
                    local > min(scores.values()) + 1e-9
                    or local > np.average(loss[m], weights=weight) + 1e-9
                ):
                    raise ValueError("Oracle loss exceeds a feasible solution")
            else:
                local = None
            table.append(
                dict(
                    group=group,
                    weighting=kind,
                    pairs=int(m.sum()),
                    records=len(np.union1d(u, v)),
                    charts=len(np.union1d(ia, ib)),
                    mass=float(weight.sum()),
                    flandre_pairs=int(incident.sum()),
                    flandre_records=len(records),
                    flandre_endpoint_share=(
                        left[ia == chart].sum() + right[ib == chart].sum()
                    )
                    / weight.sum(),
                    flandre_pair_share=weight[incident].sum() / weight.sum(),
                    **scores,
                    global_record_oracle=np.average(loss[m], weights=weight),
                    local_oracle=local,
                )
            )
    df = pd.DataFrame(table)
    overall = df.loc[df.weighting.eq("record")].set_index("group")
    cells = overall.loc[list(length.CELLS)]
    hard_route = float(np.average(cells[list(MODELS)].min(axis=1), weights=cells.mass))
    np.testing.assert_allclose(
        np.average(cells.global_record_oracle, weights=cells.mass),
        info["nll"],
        rtol=0,
        atol=1e-12,
    )
    print(
        overall[["pairs", "H60", "DCR", "global_record_oracle", "local_oracle"]].round(
            6
        )
    )
    print("Hindsight selection by duration", hard_route)
    df.to_csv(OUT / "weights.csv", index=False)
    report = dict(
        protocol=p4.PROTOCOL,
        scope="diagnostic_only",
        test_rows=p4.manifest()["coverage"]["test"],
        chart_constants=minima,
        dan_separate_constant_fit=dan_info,
        test_slopes=slopes,
        duration_hindsight_nll=hard_route,
        duration_gain=old["all"]["nll"]["H60"] - hard_route,
        local_hindsight_nll=float(np.average(cells.local_oracle, weights=cells.mass)),
    )
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    analyze()
