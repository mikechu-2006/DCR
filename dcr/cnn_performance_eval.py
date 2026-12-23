"""P4 validation for local difficulty curves. All ACC inputs are fractions.

The integrated ranking uses 256 midpoints of the empirical train quantile
function. Each comparable record has equal mass. A separate sensitivity check
gives each comparable player segment equal mass. No validation outcomes enter
either distribution. LOO predicts the best *visible* smoothed ACC on one held
chart using only the same segment's remaining charts to estimate ability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILES = 256
TARGETS = (95, 97, 98, 99)


def train_grid(rows, size=QUANTILES):
    """Empirical inverse CDF, with one vote per record or per segment."""
    if not rows.split.eq("train").all() or rows.duplicated(["player_id", "beatmap_id"]).any():
        raise ValueError("Expected unique player-segment/chart training records")
    n = rows.groupby("player_id").beatmap_id.transform("size").to_numpy()
    keep = n > 1
    x = -np.expm1(rows.loss.to_numpy(dtype=np.float64)[keep])
    if not len(x) or not ((x > 0) & (x < 1)).all() or size <= 0:
        raise ValueError("Need comparable training records with valid ACC and a positive grid size")
    order = np.argsort(x)
    x = x[order]
    levels = (np.arange(size) + .5) / size
    segment_cdf = np.cumsum(1. / n[keep][order])
    record = x[np.searchsorted(np.arange(1, len(x) + 1), levels * len(x))]
    segment = x[np.searchsorted(segment_cdf, levels * segment_cdf[-1])]
    return record, segment


class Curve:
    """Piecewise analytic threshold inversion from positive-mass onsets.

    Use distance z from the maximum local score as the coordinate. At each
    knot z[i], store the linear and (if requested) quadratic excess budgets.
    Increments are nonnegative, including for ties and nearly flat charts.
    """

    def __init__(self, r, mass, power):
        r, mass = np.asarray(r, dtype=np.float64), np.asarray(mass, dtype=np.float64)
        if (power not in (1, 2) or r.ndim != 1 or not r.size or r.shape != mass.shape
                or not np.isfinite(r).all() or not np.isfinite(mass).all() or (mass <= 0).any()):
            raise ValueError("Expected p=1 or 2 and finite local scores with positive onset counts")
        self.power = power
        order = np.argsort(-r)
        self.top = r[order[0]]
        self.z = self.top - r[order]
        self.mass = np.cumsum(mass[order]) / mass.sum()
        delta = np.diff(self.z, prepend=0.)
        prev = np.r_[0., self.mass[:-1]]
        self.linear = np.cumsum(prev * delta)
        self.budget = self.linear
        if power == 2:
            self.budget = np.cumsum((2 * np.r_[0., self.linear[:-1]] + prev * delta) * delta)

    def performance(self, acc):
        """Invert ACC, taking the left limit at 100%."""
        target = 1. - np.asarray(acc, dtype=np.float64)
        if not ((target >= 0) & (target <= 1)).all():
            raise ValueError("ACC must lie in [0, 1]")
        idx = np.searchsorted(self.budget, target, side="right") - 1
        remainder = target - self.budget[idx]
        denominator = self.mass[idx]
        if self.power == 2:
            g = self.linear[idx]
            denominator = g + np.sqrt(g**2 + denominator * remainder)
        # Only the zero budget can yield a zero denominator.
        return self.top - self.z[idx] - remainder / np.where(denominator == 0, 1., denominator)

    def accuracy(self, theta):
        """Forward ACC, without clipping the unbounded proxy loss."""
        offset = self.top - np.asarray(theta, dtype=np.float64)
        idx = np.maximum(np.searchsorted(self.z, offset, side="right") - 1, 0)
        d = np.maximum(offset - self.z[idx], 0.)
        excess = self.mass[idx] * d
        if self.power == 2:
            excess = (2 * self.linear[idx] + excess) * d
        return 1. - (self.budget[idx] + excess)


def other_mean(values, segment):
    """Input must contain only comparable segments, one record per chart."""
    n = np.bincount(segment)[segment]
    if (n < 2).any():
        raise ValueError("Missing reference charts")
    return (np.bincount(segment, weights=values)[segment] - values) / (n - 1)


def _errors(pred, observed, prefix):
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite LOO predictions")
    bounded = np.clip(pred, 0., 1.)
    error = 100 * (bounded - observed)
    return {
        f"{prefix}_mae_pp": float(np.mean(np.abs(error))),
        f"{prefix}_rmse_pp": float(np.sqrt(np.mean(error**2))),
        f"{prefix}_bias_pp": float(np.mean(error)),
        f"{prefix}_clip_fraction": float(np.mean(bounded != pred)),
    }


def evaluate(train_rows, val, charts, power, *, baseline=False):
    """Return JSON-safe metrics and per-chart scores, using validation only.

    Each charts[beatmap_id] contains (local scores, positive onset counts).
    Primary for BT is the trained p2 a=.4 readout. Its s=1 LOO diagnostics
    are exploratory because BT never trained the local scores in ACC units.
    The common curve preserves each chart's record-weighted integrated score.
    """
    if val.split != "val" or not val.rows.split.eq("val").all():
        raise ValueError("Validation is required for calibration")
    if baseline and power != 2:
        raise ValueError("The BT baseline uses p=2")
    if charts.keys() != val.pos.keys():
        raise ValueError("Missing or extra validation charts")
    if (train_rows.player_id_base.isin(val.rows.player_id_base).any()
            or train_rows.beatmap_id.isin(val.ids).any()):
        raise ValueError("Training and validation must be disjoint in accounts and charts")
    record, segment_grid = train_grid(train_rows)
    targets = np.array(TARGETS) / 100
    grid = np.r_[record, segment_grid, targets, [1 - .4**2] if baseline else []]
    comparable = val.rows.player_id.duplicated(keep=False)
    rows = val.rows.loc[comparable]
    observed = -np.expm1(rows.loss.to_numpy(dtype=np.float64))
    segment = pd.factorize(rows.player_id)[0]
    groups = rows.groupby("beatmap_id", sort=False).indices
    performances = np.empty_like(observed)
    records = []
    for bid in val.ids:
        r, mass = charts[bid]
        curve = Curve(r, mass, power)
        scores = curve.performance(grid)
        fixed = scores[2 * QUANTILES:2 * QUANTILES + len(TARGETS)]
        d97 = fixed[TARGETS.index(97)]
        mu = np.average(r, weights=mass)
        row = dict(beatmap_id=bid, integrated=scores[:QUANTILES].mean(),
                   segment_weighted=scores[QUANTILES:2 * QUANTILES].mean(),
                   gain_99_95=fixed[-1] - fixed[0],
                   active_mass_97=np.average(np.asarray(r) > d97, weights=mass),
                   local_sd=np.sqrt(np.average((np.asarray(r) - mu)**2, weights=mass)))
        row.update({f"q{q}": d for q, d in zip(TARGETS, fixed, strict=True)})
        if baseline:
            row["bt04"] = scores[-1]
        records.append(row)
        if bid in groups:
            ids = groups[bid]
            performances[ids] = curve.performance(observed[ids])

    table = pd.DataFrame(records)
    primary = "bt04" if baseline else "integrated"
    table["score"] = table[primary]
    readouts = {}
    for col in ["integrated", "segment_weighted", *(f"q{q}" for q in TARGETS), *(["bt04"] if baseline else [])]:
        readouts[col] = val.evaluate(dict(zip(val.ids, table[col], strict=True)))

    theta = other_mean(performances, segment)
    predicted = np.empty_like(theta)
    for bid, ids in groups.items():
        predicted[ids] = Curve(*charts[bid], power).accuracy(theta[ids])

    # P_common(x) = d + g(x) - E[g], with g(x) = -(1-x)^(1/p).
    center = table.integrated.to_numpy()[rows.beatmap_id.map(val.pos).to_numpy()]
    intercept = center + np.mean((1. - record)**(1. / power))
    perf_common = intercept - (1. - observed)**(1. / power)
    common_theta = other_mean(perf_common, segment)
    common_pred = 1. - np.maximum(0., intercept - common_theta)**power

    main = readouts[primary]
    metrics = dict(
        primary=primary, nll=main["nll"], beta=main["beta"], accuracy=main["acc_record"],
        readouts=readouts, power=int(power), quantiles=QUANTILES,
        loo_records=len(rows), loo_segments=int(rows.player_id.nunique()),
        loo_exploratory=bool(baseline),
        median_active_mass_97=float(table.active_mass_97.median()),
        median_gain_99_95=float(table.gain_99_95.median()),
        median_local_sd=float(table.local_sd.median()),
        **_errors(predicted, observed, "loo"), **_errors(common_pred, observed, "common"),
    )
    return metrics, table
