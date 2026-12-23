"""Exploratory comparison of long charts with and without internal breaks.

The command runs on P4 validation only. The library never calibrates within
subgroups. It accepts caller-provided per-pair losses for any fixed split.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_summary as rf  # noqa: E402
from scripts.cnn_length_features import features  # noqa: E402
from dcr.cnn_history_train import dump  # noqa: E402

ROOT = rf.base.data.RUN_DIR / "rf15"
GROUPS = ("other_long", "both_gap")
TIME_CUTS = np.arange(120, 601, 60)
NPS_CUTS = (rf.base.NPS_CUT, 14., 18.)


def _strata(a, b, seconds, nps=None):
    code = np.digitize(seconds, TIME_CUTS, right=True)
    width = len(TIME_CUTS) + 1
    if nps is not None:
        code += width * np.digitize(nps, NPS_CUTS, right=True)
        width *= len(NPS_CUTS) + 1
    return np.minimum(code[a], code[b])*width + np.maximum(code[a], code[b])


def _overlap(strata, group, weights):
    """Match the two groups to the smaller record weight in each shared cell."""
    mass = np.bincount(2*strata + group, weights=weights, minlength=2*(strata.max()+1)).reshape(-1, 2)
    common = mass.min(axis=1)
    ratio = np.divide(common[:, None], mass, where=mass > 0, out=np.zeros_like(mass))
    adjusted = weights * ratio[strata, group]
    return adjusted, int((common > 0).sum())


def _intervals(account, w0, w1, deltas):
    """Paired account bootstrap of the raw group means and their interaction."""
    masks = (w0 + w1) > 0
    codes = np.unique(account[masks], return_inverse=True)[1]
    series = []
    for weight in (w0[masks], w1[masks]):
        series.append(np.stack([np.bincount(codes, weights=weight)] +
                               [np.bincount(codes, weights=weight*v[masks]) for v in deltas.values()], axis=1))
    values = np.stack(series, axis=1)
    rng = np.random.default_rng(20261216)
    draws = []
    for _ in range(40):
        index = rng.integers(len(values), size=(50, len(values)))
        sums = values[index].sum(axis=1)
        sums = sums[(sums[:, :, 0] > 0).all(axis=1)]
        draws.append(sums[:, :, 1:] / sums[:, :, :1])
    estimates = np.concatenate(draws)
    if not len(estimates):
        return {}
    return {name: {k: np.quantile(array[:, i], [.025, .975]).tolist() for i, k in enumerate(deltas)}
            for name, array in zip((*GROUPS, "interaction"),
                                   (estimates[:, 0], estimates[:, 1], estimates[:, 1]-estimates[:, 0]), strict=True)}


def _loo(a, b, weights, families, delta):
    """Drop all pairs touching one family, counting same-family pairs once."""
    mask = weights > 0
    ids, codes = np.unique(families, return_inverse=True)
    left, right = codes[a[mask]], codes[b[mask]]
    cross = left != right

    def retained(v):
        lost = np.bincount(left, weights=v, minlength=len(ids))
        lost += np.bincount(right[cross], weights=v[cross], minlength=len(ids))
        return v.sum()-lost

    remain = retained(weights[mask])
    keep = (remain > 1e-10) & (remain < weights.sum()-1e-10)
    if not keep.any():
        return None
    after = retained((weights*delta)[mask])[keep] / remain[keep]
    return dict(min=float(after.min()), max=float(after.max()),
                min_removed=int(ids[keep][after.argmin()]), max_removed=int(ids[keep][after.argmax()]))


def gap_summary(ds, features_df, losses):
    """Compare long pairs with breaks in both charts to all other long pairs.

    losses maps arm name to a vector in the exact dataset pair order. For
    multi-seed arms the caller averages losses, never raw scores, over seeds.
    """
    a, b = ds.ia, ds.ib
    table = features_df.loc[ds.ids]
    if len(table) != len(ds.ids):
        raise ValueError("Duplicate chart features")
    seconds, nps, gap, families = (table[k].to_numpy() for k in ("seconds", "nps", "gap_fraction", "family"))
    values = {arm: np.asarray(x, dtype=float) for arm, x in losses.items()}
    if "H60" not in values or any(x.shape != a.shape or not np.isfinite(x).all() for x in values.values()):
        raise ValueError("Expected finite per-pair losses including H60")
    delta = {"H60-"+k: values["H60"]-values[k] for k in values if k != "H60"}
    long = (seconds[a] > 120) & (seconds[b] > 120)
    group = ((gap[a] > 0) & (gap[b] > 0)).astype(int)
    weights = ds.weight * long
    out = dict(definition="Both >120 s. both_gap requires >=1 s uninterrupted internal gap on each chart.",
               units="NLL. Interaction is both_gap minus other_long. Share uses all pairs as denominator.",
               time_upper_bounds_s=TIME_CUTS.tolist(), nps_upper_bounds=list(NPS_CUTS),
               matching="Unordered pair of per-chart bins. Cell weight is min of the two group weights.",
               intervals="2000 paired account draws, fixed calibration, unadjusted for exploration or seed uncertainty.")

    def report(w):
        m = w > 0
        if not m.any():
            return None
        wt = w/w.sum()
        return dict(pairs=int(m.sum()), accounts=len(np.unique(ds.account[m])),
                    share=float(w.sum()/ds.weight.sum()), weight=float(w.sum()),
                    mean_seconds=float(wt @ ((seconds[a]+seconds[b])*.5)),
                    mean_nps=float(wt @ ((nps[a]+nps[b])*.5)),
                    nll={k: float(wt @ x) for k, x in values.items()},
                    delta={k: float(wt @ x) for k, x in delta.items()})

    raw = [weights * (group == i) for i in range(2)]
    if not all(w.sum() for w in raw):
        return dict(out, raw=dict(zip(GROUPS, map(report, raw), strict=True)))
    out["raw"] = {}
    for name, w in zip(GROUPS, raw, strict=True):
        out["raw"][name] = dict(report(w), leave_one_family_out={
            k: _loo(a, b, w, families, x) for k, x in delta.items()})
    out["raw_ci_95"] = _intervals(ds.account, *raw, delta)
    for key, density in (("matched_time", None), ("matched_time_nps", nps)):
        adjusted, count = _overlap(_strata(a, b, seconds, density), group, weights)
        out[key] = dict(shared_cells=count)
        for i, name in enumerate(GROUPS):
            w = adjusted * (group == i)
            if count:
                out[key][name] = dict(report(w), support_share=float(raw[i][w > 0].sum()/raw[i].sum()))
    for key in ("raw", "matched_time", "matched_time_nps"):
        rows = out[key]
        if all(name in rows for name in GROUPS):
            rows["interaction"] = {k: rows["both_gap"]["delta"][k]-rows["other_long"]["delta"][k]
                                   for k in delta}
    out["sensitivity"] = {}
    for name, keep in (("both_dense", (nps[a] > NPS_CUTS[0]) & (nps[b] > NPS_CUTS[0])),
                       ("without_prior_od_sets", ~np.isin(families[a], [623951, 2131507]) &
                        ~np.isin(families[b], [623951, 2131507]))):
        out["sensitivity"][name] = {k: report(w*keep) for k, w in zip(GROUPS, raw, strict=True)}
    return out


def main():
    val = rf.base.validation_set(rf.base.development_rows())
    sets = {"validation": val, "dan": rf.target_set(val, .965)}
    arms = ("H60", "H16", "M", "L", "XL")
    metrics, losses = ({k: {arm: [] for arm in arms} for k in sets} for _ in range(2))
    lengths = None
    for arm in arms:
        for seed in range(3):
            path = ROOT / str(seed) / arm
            row = rf.load_row(path, seed, arm, "joint")
            lengths = rf.read_scores(path, row, sets, lengths, metrics, losses)
    charts = features(val.ids)
    np.testing.assert_array_equal(charts.seconds, lengths/100)
    result = dict(split="val", target=.965, seeds=[0, 1, 2], metrics=metrics)
    for key, ds in sets.items():
        result[key] = item = gap_summary(ds, charts, {a: np.mean(x, axis=0) for a, x in losses[key].items()})
        gap = charts.gap_fraction.to_numpy() > 0
        both = gap[ds.ia] & gap[ds.ib]
        long = (lengths[ds.ia] > 12000) & (lengths[ds.ib] > 12000)
        for name, mask in zip(GROUPS, (long & ~both, long & both), strict=True):
            item["raw"][name]["by_seed"] = {
                "H60-"+arm: np.average(np.subtract(losses[key]["H60"], losses[key][arm]),
                                      axis=1, weights=ds.weight*mask).tolist() for arm in arms[1:]}
        print(key, item["raw"]["both_gap"]["delta"], item["raw"]["other_long"]["delta"])
    path = ROOT / "length_test/gaps_val.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, result)


if __name__ == "__main__":
    main()
