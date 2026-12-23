"""Account-level concentration of [3,6) reversals. Read only train/val partitions."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_floor as f  # noqa: E402

OUT = f.OUT.with_name("mid_bursts.json")
DRAWS = 2000
SEED = 20261220
DAY = 86400


def load(part):
    if part not in ("train", "val"):
        raise ValueError("Only train/val are supported")
    rows = f.bounds.nocap.load_records(part).reset_index(drop=True)
    if rows.timestamp.isna().any():
        raise ValueError("Missing best time")
    scores, digests = [], []
    for seed in range(3):
        folder = f.p4.RUN_DIR / "equiv" / "extension" / "50" / str(seed)
        meta = json.loads((folder / "result.json").read_text())
        cfg = meta["config"]
        path = folder / f"{part}_scores.csv"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (cfg["protocol"], cfg["code"], cfg["seed"]) != (f.p4.PROTOCOL, "HA", seed) or digest != meta[
            "files"
        ][path.name]:
            raise ValueError("Unexpected HA50 scores")
        scores.append(
            pd.read_csv(path, float_precision="round_trip")
            .set_index("beatmap_id", verify_integrity=True)
            .score
        )
        digests.append(digest)
    scores = pd.concat(scores, axis=1).mean(axis=1, skipna=False)
    pairs = f.far_pairs(rows, scores, min_gap=3)
    _, original = f.rule(rows, pairs[pairs.gap >= 6], "a995", 90)
    excluded = original.loc[original.rev == 1, "account"].unique()
    _, mid = f.rule(rows, pairs[pairs.gap < 6], "high", 90)
    rows["score"] = rows.beatmap_id.map(scores)
    rows["time_s"] = rows.timestamp.to_numpy().astype("datetime64[s]").astype(np.int64)
    _, far = f.rule(rows, pairs[pairs.gap >= 6], "high", 90)
    flagged = rows.player_id.to_numpy()[original.loc[original.rev == 1, "easy"]]
    return rows, mid, excluded, digests, far, np.unique(flagged)


def window(t, counts, days):
    """Each row is a separate allocation of counts to timestamps. Half-open windows."""
    order = np.argsort(t)
    ts = t[order]
    end = np.searchsorted(ts, ts + DAY * days, side="left")
    cs = np.pad(counts[:, order].cumsum(axis=1), ((0, 0), (1, 0)))
    return (cs[:, end] - cs[:, :-1]).max(axis=1)


def reassign(counts, groups, draws, rng):
    """Move each best record's entire reversal count within the given strata."""
    mat = np.broadcast_to(counts, (draws, len(counts))).copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        if len(idx) > 1 and counts[idx].any():
            mat[:, idx] = rng.permuted(mat[:, idx], axis=1)
    return mat


def topk(values, k):
    return np.sort(values, axis=-1)[..., -k:].sum(axis=-1)


def chart_reference(z, charts, draws, rng, lag_band=None):
    """Select alternatives without replacement for each hard record and 0.5 gap band."""
    _, codes = np.unique(charts[z.easy], return_inverse=True)
    keys = ["hard", np.floor(2 * z.gap)]
    if lag_band is not None:
        keys.append(lag_band)
    strata = z.groupby(keys, sort=False).indices
    totals = np.zeros((draws, codes.max() + 1), dtype=np.int32)
    reverse = z.rev.to_numpy() == 1
    for idx in strata.values():
        k = int(reverse[idx].sum())
        if not k:
            continue
        # Unique easy charts per fixed hard best, since each period contains one best per chart.
        allocation = np.broadcast_to(np.arange(len(idx)) < k, (draws, len(idx)))
        totals[:, codes[idx]] += rng.permuted(allocation, axis=1)
    assert np.all(totals.sum(axis=1) == reverse.sum())
    return totals


def lag_bands(lag):
    return np.select([lag < -30, lag < -7, lag <= 7, lag <= 30], [0, 1, 2, 3], default=4)


def chronology(rows, pairs):
    """Compare each reversal with non-reversals matched on one endpoint and gap."""
    t = rows.time_s.to_numpy()
    lag = (t[pairs.hard] - t[pairs.easy]) / DAY
    rev = pairs.rev.to_numpy() == 1
    eligible = rows.loss.to_numpy(float)[pairs.easy] >= f.bounds.CAP
    assert eligible[rev].all()
    out = dict(
        reversals=int(rev.sum()),
        later=int((lag[rev] > 0).sum()),
        median_days=float(np.median(lag[rev])),
        later30=int((lag[rev] > 30).sum()),
        later30_weight_share=float(pairs.w[rev & (lag > 30)].sum() / pairs.w[rev].sum()),
    )
    bands = lag_bands(lag)
    for label, mask in (("all", np.ones(len(lag), bool)), ("eligible", eligible), ("reversed", rev)):
        out[label + "_bins"] = np.bincount(bands[mask], minlength=5).tolist()
    data = pairs.assign(band=np.floor(pairs.gap * 2), later=lag > 0, later30=lag > 30, lag=lag)
    for side in ("hard", "easy"):
        keys = [side, "band"]
        ref = data[eligible & pairs.rev.eq(0)].groupby(keys)[["later", "later30", "lag"]].mean()
        matched = data[rev].join(ref, on=keys, rsuffix="_control").dropna(subset=["lag_control"])
        out["same_" + side] = dict(
            n=len(matched),
            **{
                c: float(matched[c].mean())
                for c in ["later", "later_control", "later30", "later30_control", "lag", "lag_control"]
            },
        )
    return out


def account(rows, group, draws, rng):
    # With the double-high mask a >99.5% easy record cannot be reversed.
    z = group[rows.loss.to_numpy(float)[group.easy] >= f.bounds.CAP]
    r = z[z.rev == 1]
    assert len(r) == (group.rev == 1).sum() > 0
    ids, inv = np.unique(z.easy, return_inverse=True)
    records = rows.iloc[ids]
    counts = np.bincount(inv, weights=z.rev.eq(1), minlength=len(ids)).astype(int)
    active = counts > 0
    t = records.time_s.to_numpy()
    charts = rows.beatmap_id.to_numpy()
    easy = np.unique(charts[r.easy], return_counts=True)[1]
    hard = np.unique(charts[r.hard], return_counts=True)[1]
    result = dict(
        pairs=len(group),
        eligible=len(z),
        reversals=len(r),
        mass=float(r.w.sum()),
        easy_charts=len(easy),
        hard_charts=len(hard),
        records=int(active.sum()),
        hard_records=r.hard.nunique(),
        eligible_records=len(ids),
        easy1=int(easy.max()),
        easy3=int(topk(easy, 3)),
        hard1=int(hard.max()),
        hard3=int(topk(hard, 3)),
        record1=int(counts.max()),
        span_days=float(np.ptp(t[active]) / DAY),
        hard_earlier=int((rows.time_s.to_numpy()[r.hard] < rows.time_s.to_numpy()[r.easy]).sum()),
    )
    for days in (1, 3, 7):
        result[f"pairs{days}d"] = int(window(t, counts[None, :], days)[0])
        result[f"distinct{days}d"] = int(window(t, active[None, :], days)[0])
    ref = {}
    if draws:
        times = rows.time_s.to_numpy()
        bands = lag_bands((times[z.hard] - times[z.easy]) / DAY)
        for suffix, lag in [("", None), ("_lag", bands)]:
            chart_counts = chart_reference(z, charts, draws, rng, lag)
            ref["easy1" + suffix] = chart_counts.max(axis=1)
            ref["easy3" + suffix] = topk(chart_counts, 3)
        segment = records.player_seg.to_numpy()
        band = np.floor(records.score).astype(int)
        matched = pd.factorize(pd.MultiIndex.from_arrays([segment, band]))[0]
        local = pd.factorize(pd.MultiIndex.from_arrays([segment, band, t // (30 * DAY)]))[0]
        for suffix, groups in [("", segment), ("_matched", matched), ("_local", local)]:
            mat = reassign(counts, groups, draws, rng)
            for days in (1, 3, 7):
                ref[f"pairs{days}d" + suffix] = window(t, mat, days)
                ref[f"distinct{days}d" + suffix] = window(t, mat > 0, days)
    return result, ref


def describe(z):
    r = z[z.rev == 1]
    per = r.groupby("account").size().sort_values(ascending=False, kind="stable")
    return dict(
        pairs=len(z),
        ties=int(z.rev.eq(0.5).sum()),
        reversals=len(r),
        accounts=z.account.nunique(),
        reversing_accounts=len(per),
        records=r.easy.nunique(),
        top10=int(per.iloc[:10].sum()),
        top10_share=float(per.iloc[:10].sum() / len(r)),
        weighted_rate=float(r.w.sum() / z.w.sum()),
    )


def summarize(selected):
    a = pd.DataFrame([row for row, ref in selected])
    sums = a.drop(columns="span_days").sum().to_dict()
    summary = dict(
        accounts=len(a),
        totals=sums,
        median=a.median().to_dict(),
        at_least_half={
            col: int((a[col] * 2 >= a.reversals).sum())
            for col in ("easy1", "easy3", "pairs1d", "pairs3d", "pairs7d")
        },
        multi_record_accounts=int((a.records >= 3).sum()),
        three_in_7d=int((a.distinct7d >= 3).sum()),
        three_and_half_7d=int(((a.distinct7d >= 3) & (a.distinct7d * 2 >= a.records)).sum()),
    )
    if all(ref for _, ref in selected):
        summary["reference"] = {
            key: np.percentile(sum(ref[key] for _, ref in selected), [2.5, 50, 97.5]).tolist()
            for key in selected[0][1]
        }
    return summary


def analyze(part):
    rows, mid, excluded, digests, _, _ = load(part)
    z = mid[~mid.account.isin(excluded)]
    summary = dict(ha50=digests, excluded=len(excluded), before=describe(mid), after=describe(z))
    assert len(excluded) == dict(train=351, val=17)[part]
    ranking = (
        z.groupby("account").rev.agg(lambda x: (x == 1).sum()).sort_values(ascending=False, kind="stable")
    )
    if part == "val":
        assert (len(z), int(ranking.sum()), int(ranking.iloc[:10].sum())) == (31582, 505, 225)
    rng = np.random.default_rng(SEED)
    accounts = []
    groups = z.groupby("account")
    for key, count in ranking.items():
        if count < min(5, ranking.iloc[9]):
            break
        draws = DRAWS if count >= ranking.iloc[9] else 0
        accounts.append(account(rows, groups.get_group(key), draws, rng))
    summary["ranks"] = [row for row, ref in accounts[:10]]
    summary["top10"] = summarize(accounts[:10])
    summary["ranks2_10"] = summarize(accounts[1:10])
    summary["including_ties"] = summarize(accounts[: int((ranking >= ranking.iloc[9]).sum())])
    summary["at_least_5"] = summarize(accounts[: int((ranking >= 5).sum())])
    summary["timing"] = {
        key: chronology(rows, group)
        for key, group in [
            ("excluded", mid[mid.account.isin(excluded)]),
            ("after", z),
            ("top10", z[z.account.isin(ranking.index[:10])]),
            ("others", z[~z.account.isin(ranking.index[:10])]),
        ]
    }
    print(part, summary["before"], summary["after"], summary["timing"]["top10"], flush=True)
    return summary


def main():
    report = dict(seed=SEED, draws=DRAWS, percentiles=[2.5, 50, 97.5])
    for part in ("val", "train"):
        report[part] = analyze(part)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
