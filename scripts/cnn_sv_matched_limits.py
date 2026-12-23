"""How many individual development charts can paired CS observations resolve?

Per chart, choose one pair per user with identical settings of all other mods.
The direction tested is better accuracy with CS (or crossing 96.5% only with
CS). The sign test conditions on unequal raw accuracies. Exact McNemar
conditions on discordant crossings. Both require exchangeability of the
directions under the null and independent users within a chart. The estimates
are descriptive given player self-selection, practice and score retention.
No per-player records are written.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cnn_sv_behavior import OUT, RUN, load_scores  # noqa: E402

ALPHA = 0.05
WINDOWS = {"any": None, "30d": 720, "7d": 168, "24h": 24}


def smallest_all_positive(family_size):
    """Minimum informative count that can pass Holm at the first rank."""
    return math.ceil(math.log2(family_size / ALPHA))


def power_example(family_size):
    """Illustrative first sample size reaching 80% power at 80% win probability."""
    counts = np.arange(1, 501)
    critical = binom.isf(ALPHA / family_size, counts, 0.5).astype(int) + 1
    power = binom.sf(critical - 1, counts, 0.8)
    i = np.flatnonzero(power >= 0.8)[0]
    n, k = int(counts[i]), int(critical[i])
    assert binom.sf(k - 1, n, 0.5) <= ALPHA / family_size < binom.sf(k - 2, n, 0.5)
    return dict(informative_users=n, min_positive=k, power=float(power[i]))


def holm(p):
    n = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(n)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(n, 0, -1))
    )
    return adjusted


def nearest_pairs(scores):
    # Select on time, never on the sign or magnitude of an outcome.
    matches = scores[scores.cs].merge(
        scores[~scores.cs], on=["user", "beatmap_id", "other"], suffixes=("_on", "_off")
    )
    matches["hours"] = (
        matches.date_on - matches.date_off
    ).abs().dt.total_seconds() / 3600
    pairs = matches.sort_values(["hours", "sid_on", "sid_off"]).drop_duplicates(
        ["user", "beatmap_id"]
    )
    cs = pairs.acc_on
    plain = pairs.acc_off
    return pairs.assign(
        positive=cs > plain,
        negative=cs < plain,
        over=(cs >= 0.965) & (plain < 0.965),
        under=(plain >= 0.965) & (cs < 0.965),
    )


def counts(pairs, ids):
    table = (
        pairs.groupby("beatmap_id")
        .agg(
            pairs=("user", "size"),
            positive=("positive", "sum"),
            negative=("negative", "sum"),
            over=("over", "sum"),
            under=("under", "sum"),
        )
        .reindex(ids, fill_value=0)
    )
    assert (table.over <= table.positive).all() and (
        table.under <= table.negative
    ).all()
    return table


def hist(values):
    kinds, frequencies = np.unique(values, return_counts=True)
    return {str(x): int(n) for x, n in zip(kinds, frequencies)}


def test_summary(yes, no, idx):
    n_total = (yes + no).to_numpy()
    # An unobserved chart has no evidence and keeps its multiplicity slot.
    p = binom.sf(yes.to_numpy() - 1, n_total, 0.5)
    assert np.isfinite(p).all() and (p[n_total == 0] == 1).all()
    adjusted = holm(p)[idx]
    subgroup = holm(p[idx])
    raw = p[idx]
    n = n_total[idx]
    pos = yes.to_numpy()[idx]
    active = n > 0
    best = raw.min()
    return dict(
        positive=int(pos.sum()),
        negative=int((n - pos).sum()),
        informative_pairs=int(n.sum()),
        observed_charts=int(active.sum()),
        max_pairs=int(n.max()),
        charts_by_informative_pairs=hist(n),
        enough_for_raw_if_unanimous=int((n >= smallest_all_positive(1)).sum()),
        enough_for_first_holm_if_unanimous=int(
            (n >= smallest_all_positive(len(yes))).sum()
        ),
        min_p=float(best),
        charts_at_minimum=[int(i) for i in yes.index[idx][(raw == best) & active]]
        if best < 1
        else [],
        p_distribution_informative_only=hist(raw[active]),
        nominal_005=int((raw <= ALPHA).sum()),
        min_holm_all=float(adjusted.min()),
        holm_all_005=int((adjusted <= ALPHA).sum()),
        min_holm_within_group=float(subgroup.min()),
        holm_within_group_005=int((subgroup <= ALPHA).sum()),
    )


def summarize(table, idx):
    sign = test_summary(table.positive, table.negative, idx)
    mcnemar = test_summary(table.over, table.under, idx)
    size = table.pairs.to_numpy()[idx]
    return dict(
        charts=len(size),
        pairs=int(size.sum()),
        charts_with_pairs=int((size > 0).sum()),
        charts_by_pairs=hist(size),
        tied_acc=int(size.sum()) - sign["informative_pairs"],
        concordant_crossings=int(size.sum()) - mcnemar["informative_pairs"],
        sign=sign,
        mcnemar=mcnemar,
    )


def account_summary(pairs):
    """Average within accounts before resampling, keeping the chart pool fixed."""
    diff = 100 * (pairs.acc_on - pairs.acc_off)
    net = pairs.over.astype(int) - pairs.under.astype(int)
    per = (
        pairs.assign(diff=diff, net=net)
        .groupby("user")
        .agg(
            charts=("beatmap_id", "nunique"),
            accuracy_pp=("diff", "mean"),
            crossings=("net", "sum"),
            crossing_rate=("net", "mean"),
        )
    )
    if per.empty:
        return {"accounts": 0}
    rng = np.random.default_rng(180)
    draw = rng.integers(0, len(per), size=(5000, len(per)))
    metrics = {}
    for key in ("accuracy_pp", "crossings", "crossing_rate"):
        values = per[key].to_numpy().round(12)
        sample = values[draw]
        metrics[key] = dict(
            positive=int((values > 0).sum()),
            negative=int((values < 0).sum()),
            tied=int((values == 0).sum()),
            mean=float(values.mean()),
            median=float(np.median(values)),
            mean_ci95=np.quantile(sample.mean(axis=1), [0.025, 0.975]).tolist(),
            median_ci95=np.quantile(np.median(sample, axis=1), [0.025, 0.975]).tolist(),
        )
    return dict(
        accounts=len(per),
        multiple=int((per.charts >= 2).sum()),
        charts_per_user=hist(per.charts),
        metrics=metrics,
        pair_mean_pp=float(diff.mean()),
        pair_median_pp=float(diff.median()),
        cs_later=int((pairs.date_on > pairs.date_off).sum()),
        median_hours=float(pairs.hours.median()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path)
    args = parser.parse_args()
    features = pd.read_csv(RUN / "sv_filter/features.csv", index_col="beatmap_id")
    assert features.index.is_unique and features.split.value_counts().to_dict() == dict(
        train=10993, val=2113
    )
    groups = dict(
        all=np.ones(len(features), dtype=bool),
        F_ge_4=(features.big_active_rate >= 4).to_numpy(),
    )
    assert groups["F_ge_4"].sum() == 225
    scores = load_scores(features, args.sql_dir)
    pairs = nearest_pairs(scores)
    results = {}
    for window, hours in WINDOWS.items():
        subset = pairs if hours is None else pairs[pairs.hours <= hours]
        chart = counts(subset, features.index)
        if window == "7d":
            reference = pd.read_csv(OUT / "behavior.csv", index_col="beatmap_id")
            for key, check in zip(
                ["pairs", "positive", "over", "under"],
                ["match7", "win7", "over965", "under965"],
            ):
                np.testing.assert_array_equal(
                    chart[key], reference.loc[chart.index, check]
                )
        results[window] = {}
        for group, idx in groups.items():
            row = summarize(chart, idx)
            selected = subset[subset.beatmap_id.isin(features.index[idx])]
            row["users"] = int(selected.user.nunique())
            row["account_summary"] = account_summary(selected)
            results[window][group] = row
            print(
                window,
                group,
                row["pairs"],
                row["charts_by_pairs"],
                [
                    (
                        r["observed_charts"],
                        r["max_pairs"],
                        r["min_p"],
                        r["nominal_005"],
                        r["holm_all_005"],
                    )
                    for r in (row["sign"], row["mcnemar"])
                ],
            )
    output = dict(
        protocol=dict(
            alpha=ALPHA,
            direction="CS better",
            cutoff=0.965,
            matching="Nearest in time per user and chart, identical other mod settings, then restrict by window",
            filters="Passes with build ID, without legacy ID, since 2024-01, development charts",
            family="Holm across 13106 charts separately for each window and endpoint. Charts without informative observations have p=1. Within-group adjustment is sensitivity only.",
            windows_hours=WINDOWS,
            frequency="big_active_rate >= 4",
            bootstrap="5000 percentile draws over equal-weight accounts with a fixed chart pool. Accuracy is in percentage points, crossings are integer net counts, crossing_rate is the average of +1/0/-1 across matched charts.",
            lower_bounds_unanimous=dict(
                nominal=smallest_all_positive(1),
                holm_F_ge_4_first=smallest_all_positive(int(groups["F_ge_4"].sum())),
                holm_all_first=smallest_all_positive(len(features)),
            ),
            hypothetical_80pct_win_first_n_with_80pct_power=dict(
                nominal=power_example(1),
                holm_F_ge_4_first=power_example(int(groups["F_ge_4"].sum())),
                holm_all_first=power_example(len(features)),
            ),
        ),
        results=results,
    )
    (OUT / "matched_limits.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
