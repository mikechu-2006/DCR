"""Diagnose score-gap reversals at frozen HA50 scores. Write aggregates only.

Restore high-ACC best records solely for the existing split's accounts and charts.
This changes the population of comparisons, never the official SV35 files.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_ha50_link as ha  # noqa: E402

p4 = ha.p4
RAW = p4.ROOT / "data/processed/step0_full.parquet"
KEY = ["player_id_base", "player_seg", "beatmap_id"]
DRAWS = 5000


def restore(ds):
    # The 180-day clock starts on the account's first play, before selecting charts.
    filt = [("player_id", "in", ds.rows.player_id_base.unique().tolist())]
    dates = pd.read_parquet(RAW, columns=["player_id", "timestamp"], filters=filt)
    first = dates.groupby("player_id").timestamp.min()
    del dates
    plays = pd.read_parquet(RAW, columns=["player_id", "beatmap_id", "timestamp", "playcount_cur", "loss"],
                            filters=filt + [("beatmap_id", "in", ds.ids)])
    plays["player_seg"] = ((plays.timestamp - plays.player_id.map(first)) // pd.Timedelta(days=180)).astype("int32")
    plays.rename(columns={"player_id": "player_id_base"}, inplace=True)
    plays["n_plays"] = plays.groupby(KEY, sort=False).loss.transform("size")
    best = plays.sort_values(["loss", "timestamp", "playcount_cur"]).drop_duplicates(KEY)
    best = best[(best.n_plays >= 2) & (best.loss.astype(float) < np.log1p(-.90))].copy()
    best["added"] = best.loss.astype(float) < np.log1p(-.995)
    ref = ds.rows.set_index(KEY, verify_integrity=True)
    keep = best[~best.added].set_index(KEY, verify_integrity=True)
    if len(ref) != len(keep):
        raise ValueError("Reconstructed record count differs")
    for k in ("timestamp", "playcount_cur", "n_plays", "loss"):
        np.testing.assert_array_equal(ref[k], keep.loc[ref.index, k])
    return best.reset_index(drop=True)


def comparisons(best, ds, scores, frames):
    groups = best.groupby(KEY[:2], sort=False)
    blocks = [idx[np.array(np.triu_indices(len(idx), 1))] for idx in groups.indices.values() if len(idx) >= 2]
    i, j = np.concatenate(blocks, axis=1)
    size = groups.loss.transform("size").to_numpy()
    total = len(i)
    chart = best.beatmap_id.map(ds.pos).to_numpy()
    d = scores[chart]
    use = np.abs(d[i]-d[j]) >= 4
    i, j = i[use], j[use]
    h, e = np.where(d[i] > d[j], i, j), np.where(d[i] > d[j], j, i)
    loss = best.loss.to_numpy()
    rev = (1+np.sign(loss[e]-loss[h]))/2
    restored = best.added.to_numpy()
    w = 2./(size[h]-1)
    # Positions change when restoring records. Preserve the original best-row index for matching.
    record = best.index.to_numpy()
    df = pd.DataFrame(dict(account=best.player_id_base.to_numpy()[h], hard=record[h], easy=record[e], gap=d[h]-d[e],
                           short=frames[chart[e]] <= 6000, w=w, rev=rev, wr=w*rev,
                           added_h=restored[h], added_e=restored[e]))
    return total, df


def describe(df):
    return dict(pairs=len(df), accounts=int(df.account.nunique()), weight=float(df.w.sum()),
                reversals=int((df.rev == 1).sum()), ties=int((df.rev == .5).sum()),
                reversed_accounts=int(df.loc[df.rev == 1, "account"].nunique()),
                reversed_easy_records=int(df.loc[df.rev == 1, "easy"].nunique()),
                rate=float(df.wr.sum()/df.w.sum()) if len(df) else None)


def contrast(a, b):
    """Account-clustered ratio differences. Each input holds weight and weighted reversal."""
    parts = [z.groupby("account")[["w", "wr"]].sum() for z in (a, b)]
    data = pd.concat(parts, axis=1).fillna(0).to_numpy()
    rng = np.random.default_rng(20261219)
    rates = np.empty((DRAWS, 2))
    for offset in range(0, DRAWS, 100):
        idx = rng.integers(len(data), size=(100, len(data)))
        sums = data[idx].sum(axis=1)
        rates[offset:offset+100] = sums[:, 1::2]/sums[:, ::2]
    sums = data.sum(axis=0)
    left, right = sums[1::2]/sums[::2]
    interval = np.quantile(rates[:, 1]-rates[:, 0], [.025, .975])
    return dict(accounts=len(data), left=float(left), right=float(right), change=float(right-left),
                account95=interval.tolist())


def matched(a, b, key, uniform=False):
    # Identical account, 180-day segment and anchor score, common weights for the two bins.
    grouped = [z.groupby([key, "account"])[["w", "wr"]].sum() for z in (a, b)]
    idx = grouped[0].index.intersection(grouped[1].index)
    if idx.empty:
        raise ValueError("No common anchors")
    left, right = (z.loc[idx] for z in grouped)
    weight = np.minimum(left.w, right.w) if not uniform else pd.Series(1., index=idx)

    def part(z):
        return pd.DataFrame(dict(w=weight, wr=weight*z.wr/z.w)).reset_index()

    return dict(records=len(idx), left_pairs=int(a[key].isin(idx.get_level_values(key)).sum()),
                right_pairs=int(b[key].isin(idx.get_level_values(key)).sum()), **contrast(part(left), part(right)))


def split_report(split, cache):
    ds = p4.evaluation(split)
    scores, files = ha.load(ds, cache.frames)
    d = scores["ensemble"]
    frames = np.array([cache.frames[i] for i in ds.ids])
    best = restore(ds)
    old = best[~best.added]
    n, base = comparisons(old, ds, d, frames)
    n_new, new = comparisons(best, ds, d, frames)
    if n != len(ds.y):
        raise ValueError("Different original pair count")
    gap = d[ds.ib]-d[ds.ia]
    original = np.where(gap > 0, 1-ds.y, ds.y)
    report = dict(records=len(old), restored_records=len(best)-len(old), pairs=n, expanded_pairs=n_new, files=files)
    bins = {"4-5": (4, 5), "5-6": (5, 6), "6+": (6, np.inf), "6-7": (6, 7), "7-9": (7, 9), "9+": (9, np.inf)}
    for name, (lo, hi) in bins.items():
        a, b = [df[(df.gap >= lo) & (df.gap < hi)] for df in (base, new)]
        take = (np.abs(gap) >= lo) & (np.abs(gap) < hi)
        if take.sum() != len(a):
            raise ValueError("Different bin count")
        np.testing.assert_allclose([a.w.sum(), a.wr.sum()], [ds.weight[take].sum(), ds.weight[take]@original[take]],
                                   atol=1e-9, rtol=0.)
        entry = report[name] = dict(official=describe(a), expanded=describe(b), change=contrast(a, b))
        if name == "6+":
            keys = ["hard", "easy"]
            orig = b[~b.added_h & ~b.added_e]
            pd.testing.assert_frame_equal(a.set_index(keys)[["rev", "gap"]].sort_index(),
                                          orig.set_index(keys)[["rev", "gap"]].sort_index())
            entry["composition"] = {k: describe(b[mask]) for k, mask in {
                "old_reweighted": ~b.added_h & ~b.added_e, "easy_only": ~b.added_h & b.added_e,
                "hard_only": b.added_h & ~b.added_e, "both": b.added_h & b.added_e}.items()}
            entry["same_hard"] = matched(a, b, "hard")
            entry["short_easy"] = describe(a[a.short])
            entry["short_easy_error_share"] = float(a.wr[a.short].sum()/a.wr.sum())
            entry["top_two_error_share"] = float(a.groupby("account").wr.sum().nlargest(2).sum()/a.wr.sum())
        print(split, name, len(a), round(entry["official"]["rate"]*100, 3),
              len(b), round(entry["expanded"]["rate"]*100, 3), flush=True)
    for name, frame in (("official", base), ("expanded", new)):
        a = frame[(frame.gap >= 5) & (frame.gap < 6)]
        b = frame[frame.gap >= 6]
        report[name] = dict(delta=contrast(a, b), same_easy=matched(a, b, "easy"), same_hard=matched(a, b, "hard"),
                            same_easy_equal=matched(a, b, "easy", True))
    return report


def main():
    cache = p4.ChartCache()
    out = dict(protocol=p4.PROTOCOL, draws=DRAWS, step0_sha256=ha.ext.sha(RAW))
    for split in ("val", "test"):
        out[split] = split_report(split, cache)
        print(split, out[split]["6+"]["same_hard"], out[split]["official"], flush=True)
    dest = ha.du.ROOT / "readout/gap_reversals.json"
    dest.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
