"""Frozen-A skill-margin diagnostics, using no-ceiling training and validation only.

No scores are fitted. The evidence for an account's skill comes only from
other charts in the same 180-day period. Raw score directions, smoothed labels
and record weights stay fixed. Only aggregate statistics leave the process.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as p4  # noqa: E402

OUT = p4.RUN_DIR / "easy_pair.json"
GROUPS = ("missing", "neither", "one_only", "both")
EDGES = np.array([1, 2, 3, 4, 5, 6, 7, 9])
RANGES = ("0-1", "1-2", "2-3", "3-4", "4-5", "5-6", "6-7", "7-9", "9+")
MARGINS = ("missing", "<-3", "-3..0", "0..1", "1..2", "2..3", "3..4", "4..6", "6+")
METRICS = ("pairs", "mass", "rev", "strong", "perfect", "perfect_rev", "high", "high_rev", "ties", "tiny")
RULES = ((3, 3), (3, 4), (3, 6), (1, 3))
BANDS = {"all": slice(None), "0-1": 0, "1-3": 1, "3-6": 2, "tail": 3}
PACK = dict(account=np.uint16, char_key=np.uint32, slot=np.uint8, group=np.uint8, rev=np.float32,
            strong=bool, perfect=bool, w=np.float64)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(split, ids):
    if split not in ("train", "val"):
        raise ValueError("Development only")
    files = []
    values = []
    for seed in range(3):
        base = p4.RUN_DIR / "A" / str(seed)
        file = base / f"{split}_scores.csv"
        digest = sha(file)
        info = json.loads((base / "result.json").read_text())
        cfg = info["config"]
        if (cfg["variant"], cfg["arm"], cfg["seed"], cfg["target"], cfg["protocol"], cfg["train_rows"]) != (
            "A", "H60", seed, 50, p4.PROTOCOL, p4.manifest()["coverage"]["train"]["rows_sha256"]
        ) or info["files"][file.name] != digest:
            raise ValueError("Changed score source")
        tab = pd.read_csv(file, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
        np.testing.assert_array_equal(sorted(tab.index), ids)
        if not np.isfinite(tab.score).all() or (tab.u != 0).any():
            raise ValueError("Unexpected baseline")
        values.append(tab.loc[ids].score.to_numpy())
        files.append(digest)
    return np.mean(values, axis=0), files


def other_kth(ordered, start, count, a, b, k):
    """a,b are global positions within passed-first, descending-difficulty segments."""
    if k < 1:
        raise ValueError("Positive rank required")
    idx = start+k-1
    idx += (a <= idx)
    idx += (b <= idx)
    supported = idx < start+count
    out = np.full(len(a), np.nan)
    out[supported] = ordered[idx[supported]]
    return out


def assign(hard_margin, easy_margin, cutoff):
    """0 sparse, 1 neither too easy, 2 only easier chart, 3 both charts."""
    supported = np.isfinite(hard_margin)
    return supported.astype(np.int8) + (easy_margin >= cutoff) + (hard_margin >= cutoff)


def chunks(rows, d, chart, notes, max_pairs=100_000):
    """Stage at most max_pairs comparisons at once, except an indivisible larger segment."""
    accounts, user = np.unique(rows.player_id_base.to_numpy(), return_inverse=True)
    if len(accounts) >= 65535 or chart.max() >= 65535:
        raise ValueError("Use wider chart and account indices")
    loss = rows.loss.to_numpy(float)
    ok = loss <= np.log1p(-.965)
    row_order = np.lexsort((-d, ~ok, rows.player_id.to_numpy()))
    d, loss, ok, user, chart, notes = (x[row_order] for x in (d, loss, ok, user, chart, notes))
    segment = rows.player_id.to_numpy()[row_order]
    starts = np.r_[0, np.flatnonzero(segment[1:] != segment[:-1])+1]
    lengths = np.diff(np.r_[starts, len(rows)])
    n_pass = np.add.reduceat(ok.astype(np.int32), starts)
    weights = 2./np.maximum(1, lengths-1)
    err = np.exp(loss)
    perfect = np.abs(6*(notes+1)*err-1) < .005
    high = loss < np.log1p(-.995)
    tri = {n: np.array(np.triu_indices(n, 1)) for n in np.unique(lengths) if n > 1}
    eligible = np.flatnonzero(lengths > 1)
    bins = np.cumsum(lengths[eligible]*(lengths[eligible]-1)//2)
    pos = 0
    while pos < len(eligible):
        end = max(pos+1, int(np.searchsorted(bins, (bins[pos-1] if pos else 0)+max_pairs, side="right")))
        groups = eligible[pos:end]
        sizes = lengths[groups]
        records = np.repeat(groups, sizes*(sizes-1)//2)
        start, count = starts[records], n_pass[records]
        a, b = np.concatenate([tri[n] for n in sizes], axis=1) + start
        order = d[a] >= d[b]
        h, e = np.where(order, a, b), np.where(order, b, a)
        gap = d[h]-d[e]
        diff = err[e]-err[h]
        rev = .5 + .5*np.sign(diff)*np.sign(gap)
        char_key = np.maximum(chart[h], chart[e]).astype(np.uint32)*65536 + np.minimum(
            chart[h], chart[e]).astype(np.uint32)
        skill = {k: other_kth(d, start, count, a, b, k) for k in (1, 3)}
        yield dict(account=user[h], char_key=char_key, w=weights[records], gap=gap, rev=rev,
                   strong=(diff >= .01) & (gap > 0), perfect=perfect[h] & perfect[e], high=high[h] & high[e],
                   ties=diff == 0, tiny=rev*(np.abs(diff) < .005), hard=d[h], easy=d[e], skill=skill)
        pos = end


def metrics(block):
    w, rev = block["w"], block["rev"]
    perfect, high = block["perfect"], block["high"]
    return np.stack([np.ones_like(w), w, w*rev, w*block["strong"], w*perfect, w*perfect*rev,
                     w*high, w*high*rev, w*block["ties"], w*block["tiny"]])


def aggregate(agg, group, gap, matrix):
    n_groups, n_bins = agg.shape[:2]
    key = group*n_bins + gap
    for i, values in enumerate(matrix):
        agg[:, :, i] += np.bincount(key, weights=values, minlength=n_groups*n_bins).reshape(n_groups, n_bins)


def ratio(x, y):
    return float(x/y) if y > 1e-10 else None


def detail(row, ref):
    pairs, mass, rev, strong, perfect, perfect_rev, high, high_rev, ties, tiny = row
    return dict(pairs=int(round(pairs)), weight=float(mass), share=ratio(mass, ref[1]),
                reverse_rate=ratio(rev, mass), reverse_share=ratio(rev, ref[2]),
                large_rate=ratio(strong, mass), large_share=ratio(strong, ref[3]),
                high=ratio(high, mass), perfect=ratio(perfect, mass), ties=ratio(ties, mass),
                perfect_reverse_share=ratio(perfect_rev, rev), tiny_reverse_share=ratio(tiny, rev),
                without_perfect=ratio(rev-perfect_rev, mass-perfect), without_high=ratio(rev-high_rev, mass-high))


def summarize(agg, names):
    sections = dict(all=agg.sum(axis=1), tail=agg[:, 6:].sum(axis=1), near=agg[:, :1].sum(axis=1))
    sections.update(dict(zip(RANGES, np.moveaxis(agg, 1, 0), strict=True)))
    result = {}
    for tag, rows in sections.items():
        total = rows.sum(axis=0)
        groups = dict(zip(names, rows, strict=True))
        if names == GROUPS:
            groups.update(any_easy=rows[2:].sum(axis=0), keep_any=rows[:2].sum(axis=0),
                          keep_both=rows[:3].sum(axis=0), supported=rows[1:].sum(axis=0))
        result[tag] = {k: detail(row, total) for k, row in {"all": total, **groups}.items()}
    return result


def margins(v):
    return np.where(np.isfinite(v), np.searchsorted([-3, 0, 1, 2, 3, 4, 6], v, side="right")+1, 0)


def paired_interval(left, right, draws=2000):
    """Account resampling conditional on fixed reference scores and matching weights."""
    if min(np.count_nonzero(left[:, 0]), np.count_nonzero(right[:, 0])) < 20:
        return None
    rng = np.random.default_rng(20261219)
    table = np.column_stack([left[:, :3], right[:, :3]])
    table = table[(left[:, 0]+right[:, 0]) > 0]
    n = len(table)
    out = []
    for step in range(0, draws, 50):
        size = min(draws-step, 50)
        idx = rng.integers(n, size=(size, n)) + np.arange(size)[:, None]*n
        sample = np.bincount(idx.ravel(), minlength=n*size).reshape(size, n) @ table
        a, r, s, b, t, u = sample.T
        valid = (a > 0) & (b > 0)
        out.append(np.stack([r[valid]/a[valid]-t[valid]/b[valid], s[valid]/a[valid]-u[valid]/b[valid]]))
    ci = np.quantile(np.concatenate(out, axis=1), [.025, .975], axis=1)
    return dict(reverse=ci[:, 0].tolist(), large=ci[:, 1].tolist())


def compare(left, right):
    """Columns are matched mass, reversed, large reversed, double-perfect, its reversals, n, original mass."""
    result = {}
    for band, idx in BANDS.items():
        a, b = [x[idx].reshape(-1, x.shape[1], x.shape[2]).sum(axis=0) for x in (left, right)]
        np.testing.assert_allclose(a[:, 0].sum(), b[:, 0].sum(), rtol=1e-9)
        entry = {}
        for label, side in (("left", a), ("right", b)):
            w, rev, large, perfect, perfect_rev, count, raw = side.sum(axis=0)
            entry[label] = dict(accounts=int(np.count_nonzero(side[:, 0])),
                                reversing_accounts=int(np.count_nonzero(side[:, 1])),
                                pairs=int(round(count)), overlap=ratio(w, raw), weight=float(w),
                                reverse_rate=ratio(rev, w), large_rate=ratio(large, w),
                                perfect=ratio(perfect, w), perfect_reverse_share=ratio(perfect_rev, rev),
                                without_perfect=ratio(rev-perfect_rev, w-perfect))
        if entry["left"]["weight"] > 1e-10:
            entry["delta"] = entry["left"]["reverse_rate"] - entry["right"]["reverse_rate"]
            entry["large_delta"] = entry["left"]["large_rate"] - entry["right"]["large_rate"]
            entry["interval"] = paired_interval(a, b)
        result[band] = entry
    return result


def matched(data, exact):
    """Balance each shared stratum on the minimum of the two record weights."""
    if exact:
        keys, values = pd.factorize(data["char_key"], sort=False)
        levels = len(values)
        keys = keys.astype(np.uint32)
    else:
        keys = data["slot"]
        levels = int(keys.max())+1
    n = int(data["account"].max())+1
    band = np.searchsorted([4, 12, 24], data["slot"], side="right").astype(np.uint32)
    code = band*n+data["account"]
    del band
    masses = {}
    for group in (1, 2, 3):
        mask = data["group"] == group
        masses[group] = np.bincount(keys[mask], weights=data["w"][mask], minlength=levels)

    def side(group, common):
        mask = data["group"] == group
        factors = np.divide(common, masses[group], out=np.zeros_like(common), where=common > 0)
        idx = code[mask]
        raw = data["w"][mask]
        w = raw*factors[keys[mask]]
        rev = w*data["rev"][mask]
        perfect = data["perfect"][mask]
        matrix = [w, rev, w*data["strong"][mask], w*perfect, rev*perfect, w > 0, raw]
        return np.stack([np.bincount(idx, weights=x, minlength=4*n) for x in matrix], axis=-1).reshape(4, n, -1)

    results = {}
    for a, b in ((3, 2), (3, 1), (2, 1)):
        common = np.minimum(masses[a], masses[b])
        result = compare(side(a, common), side(b, common))
        result["strata"] = int(np.count_nonzero(common))
        results[f"{GROUPS[a]}_vs_{GROUPS[b]}"] = result
    return results


def tail_accounts(data):
    """Measure concentration within the sparse large-gap slice, without exporting IDs."""
    result = {}
    n = int(data["account"].max())+1
    tail = data["slot"] >= 24
    for g, name in enumerate(GROUPS):
        m = tail & (data["group"] == g)
        w, idx = data["w"][m], data["account"][m]
        rev = w*data["rev"][m]
        mass = np.bincount(idx, weights=w, minlength=n)
        reversals = np.bincount(idx, weights=rev, minlength=n)
        keep = (mass > 0) & (mass < mass.sum()-1e-10)
        loo = (reversals.sum()-reversals[keep])/(mass.sum()-mass[keep])
        result[name] = dict(accounts=int(np.count_nonzero(mass)), reversing_accounts=int(np.count_nonzero(reversals)),
                            reversing_pairs=int(np.count_nonzero(rev)),
                            max_reverse_share=ratio(reversals.max(), reversals.sum()),
                            drop_one_rate=[float(loo.min()), float(loo.max())] if len(loo) else None)
    return result


def study(split):
    if split not in ("train", "val"):
        raise ValueError("Development only")
    rows = p4.load_records(split)
    ids, chart = np.unique(rows.beatmap_id.to_numpy(), return_inverse=True)
    d, files = scores(split, ids)
    notes = p4.chart_table().loc[ids].notes.to_numpy(np.int64)
    ref = p4.manifest()["coverage"][split]
    rules = {f"k{k}_t{t}": np.zeros((len(GROUPS), len(RANGES), len(METRICS))) for k, t in RULES}
    marg = {side: np.zeros((len(MARGINS), len(RANGES), len(METRICS))) for side in ("hard", "easy")}
    data = {name: np.empty(ref["pairs"], dtype=dtype) for name, dtype in PACK.items()}
    offset = 0
    for block in chunks(rows, d[chart], chart, notes[chart]):
        matrix = metrics(block)
        gap = np.searchsorted(EDGES, block["gap"], side="right")
        for k, t in RULES:
            s = block["skill"][k]
            group = assign(s-block["hard"], s-block["easy"], t)
            aggregate(rules[f"k{k}_t{t}"], group, gap, matrix)
            if (k, t) == (3, 3):
                block["group"] = group
                block["slot"] = np.floor(block["gap"]*4)
                if np.max(block["slot"]) >= 256:
                    raise ValueError("Increase slot width")
                end = offset+len(gap)
                for name in data:
                    data[name][offset:end] = block[name]
                offset = end
        for side in marg:
            aggregate(marg[side], margins(block["skill"][3]-block[side]), gap, matrix)
    for agg in (*rules.values(), *marg.values()):
        np.testing.assert_allclose(agg.sum(axis=(0, 1))[:2], [ref["pairs"], ref["comparable_records"]],
                                   atol=1e-6, rtol=0.)
    out = dict(source=files, rules={k: summarize(v, GROUPS) for k, v in rules.items()},
               margins={k: summarize(v, MARGINS) for k, v in marg.items()}, tail_accounts=tail_accounts(data))
    out["matched"] = dict(quarter=matched(data, False), identical=matched(data, True))
    # Post-hoc sensitivity only. Exclude putative double-perfect rows from both arms,
    # then rebuild their shared support and weights, leaving the original data intact.
    exclude = data["perfect"]
    filtered = {**data, "group": np.where(exclude, 0, data["group"])}
    out["matched"]["identical_no_perfect"] = matched(filtered, True)
    for band in ("all", "tail"):
        print(split, band, flush=True)
        for key in ("all", *GROUPS, "any_easy"):
            r = out["rules"]["k3_t3"][band][key]
            print(key, r["pairs"], {m: round(100*r[m], 3) if r[m] is not None else None for m in
                  ("share", "reverse_rate", "reverse_share", "large_rate", "without_perfect")}, flush=True)
    return out


def main():
    result = dict(protocol=p4.PROTOCOL, baseline="A", train=study("train"), val=study("val"))
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
