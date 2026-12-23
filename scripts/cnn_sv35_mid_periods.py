"""Compare diagnostic window/account exclusions and within-window accuracy trends."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_mid_bursts as b  # noqa: E402

OUT = b.OUT.with_name("mid_periods.json")


def period_table(rows, mid, far):
    groups = rows.assign(high=rows.loss.to_numpy(float) < b.f.bounds.CAP).groupby("player_id")
    table = groups.agg(
        account=("player_id_base", "first"),
        seg=("player_seg", "first"),
        n=("beatmap_id", "size"),
        high=("high", "sum"),
    )
    assert groups.player_id_base.nunique().max() == groups.player_seg.nunique().max() == 1
    n, h = table.n, table.high
    table["pairs"] = (n * (n - 1) - h * (h - 1)) // 2
    table["mass"] = 2 * table.pairs / (n - 1).clip(lower=1)
    table["a995_pairs"] = (n - h) * (n - h - 1) // 2
    for name, z in [("mid", mid), ("far", far)]:
        ids = rows.player_id.to_numpy()
        assert np.array_equal(ids[z.easy], ids[z.hard])
        reverse = z.rev.eq(1)
        stats = (
            z.assign(r=reverse, wr=z.w * reverse)
            .groupby(ids[z.easy])
            .agg(pairs=("rev", "size"), r=("r", "sum"), mass=("w", "sum"), wr=("wr", "sum"))
        )
        table = table.join(stats.add_prefix(name + "_")).fillna(0)
    return table


def count(table):
    s = table.sum()
    out = dict(
        accounts=table.account.nunique(),
        periods=len(table),
        active=int((table.pairs > 0).sum()),
        records=int(s.n),
        pairs=int(s.pairs),
        mass=float(s.mass),
        a995_pairs=int(s.a995_pairs),
    )
    for key in ["mid", "far"]:
        mass = s[key + "_mass"]
        out[key] = dict(
            pairs=int(s[key + "_pairs"]),
            reversals=int(s[key + "_r"]),
            mass=float(mass),
            wr=float(s[key + "_wr"]),
            rate=float(s[key + "_wr"] / mass) if mass else None,
        )
    return out


def comparison(table, marked):
    accounts = table.loc[marked, "account"].unique()
    in_account = table.account.isin(accounts)
    recovered = table[in_account & ~marked]
    return dict(
        marked=count(table[marked]),
        remove_accounts=count(table[~in_account]),
        remove_periods=count(table[~marked]),
        recovered=count(recovered),
        recovered_active_accounts=recovered[recovered.pairs > 0].account.nunique(),
        marked_first=count(table[marked & table.seg.eq(0)]),
    )


def progression(rows, mid, far):
    # Omit every endpoint of a >=3 reversal. Selection is still retrospective.
    r = pd.concat([z[z.rev == 1] for z in [mid, far]])
    discard = np.union1d(r.easy, r.hard)
    d, t, n = (rows[c].to_numpy() for c in ["score", "time_s", "n_plays"])
    acc = -100 * np.expm1(rows.loss.to_numpy(float))
    result = []
    for key, idx in rows.drop(index=discard).groupby("player_id").groups.items():
        if len(idx) < 2:
            continue
        ids = idx.to_numpy()
        i, j = ids[np.array(np.triu_indices(len(ids), 1))]
        mask = (np.abs(d[i] - d[j]) <= 0.25) & (np.abs(t[i] - t[j]) > 30 * b.DAY)
        if not mask.any():
            continue
        i, j = i[mask], j[mask]
        early, late = np.where(t[i] < t[j], i, j), np.where(t[i] < t[j], j, i)
        for mode, ok in [("all", np.ones(len(i), bool)), ("same_plays", n[early] == n[late])]:
            # Closest difficulty first. Do not reuse a best record within a period.
            seen = set()
            diff = []
            for k in np.argsort(np.abs(d[late] - d[early]), kind="stable"):
                a, c = early[k], late[k]
                if ok[k] and a not in seen and c not in seen:
                    seen.update([a, c])
                    diff.append(acc[c] - acc[a])
            if diff:
                result.append((key, mode, len(diff), np.median(diff)))
    return pd.DataFrame(result, columns=["player_id", "mode", "size", "change"])


def trend(stats, ids):
    z = stats[stats.player_id.isin(ids)]
    out = {}
    for mode, k in [("all", 1), ("all", 3), ("same_plays", 1)]:
        x = z[(z["mode"] == mode) & (z["size"] >= k)]
        out[mode + str(k)] = dict(
            periods=len(x),
            pairs=int(x["size"].sum()),
            positive=int((x.change > 0).sum()),
            median_pp=float(x.change.median()) if len(x) else None,
        )
    return out


def analyze(part):
    rows, mid, accounts, digests, far, flagged = b.load(part)
    table = period_table(rows, mid, far)
    assert table.a995_pairs.sum() == dict(train=4920549, val=117450)[part]
    marked = table.index.isin(flagged)
    assert set(table[marked].account) == set(accounts)
    unflagged = far[(far.rev == 1) & ~np.isin(rows.player_id.to_numpy()[far.easy], flagged)]
    assert (rows.loss.to_numpy(float)[unflagged.hard] < b.f.bounds.CAP).all()
    left = table[~table.account.isin(accounts)]
    rank = left.groupby("account").mid_r.sum().sort_values(ascending=False, kind="stable")
    top = left.account.isin(rank.index[:10])
    top_active = top & left.mid_r.gt(0)
    after = left.mid_r.gt(0)
    stats = progression(rows, mid, far)
    ans = dict(
        ha50=digests,
        full=count(table),
        far_flag=comparison(table, marked),
        after_first=count(left[left.seg == 0]),
        after_later=count(left[left.seg > 0]),
        top=count(left[top]),
        top_first=count(left[top & left.seg.eq(0)]),
        top_reversing=count(left[top_active]),
        mid_flag=comparison(left, left.mid_r >= 5),
    )
    ans["trends"] = {
        name: trend(stats, group.index)
        for name, group in [
            ("far_flag", table[marked]),
            ("top_reversing", left[top_active]),
            ("after_reversing", left[after]),
            ("first_reversing", left[after & left.seg.eq(0)]),
            ("later_reversing", left[after & left.seg.gt(0)]),
            ("first_regular", left[~after & left.seg.eq(0) & left.mid_pairs.gt(0)]),
            ("later_regular", left[~after & left.seg.gt(0) & left.mid_pairs.gt(0)]),
        ]
    }
    print(part, ans["trends"], flush=True)
    return ans


if __name__ == "__main__":
    OUT.write_text(
        json.dumps({part: analyze(part) for part in ("val", "train")}, indent=2, allow_nan=False) + "\n"
    )
