"""Aggregated validation-only account concentration for frozen HA50 gaps [3,6)."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_floor_exclude17 as ex

f = ex.f
OUT = ex.OUT.with_name("mid_concentration.json")


def reference(z, draws=2000):
    """Descriptive benchmark, preserves each account's gap mix, ignores shared endpoints."""
    rng = np.random.default_rng(20261220)
    accounts = np.unique(z.account, return_inverse=True)[1]
    bins = np.floor(z.gap.to_numpy() * 4).astype(int)
    rev = z.rev.to_numpy()
    weights = z.w.to_numpy()
    strata = [(i, int(rev[i].sum())) for b in np.unique(bins) if len(i := np.flatnonzero(bins == b))]
    stats = []
    for _ in range(draws):
        picked = np.concatenate([rng.choice(i, size=n, replace=False) for i, n in strata])
        u = accounts[picked]
        counts = np.bincount(u, minlength=accounts.max() + 1)
        mass = np.bincount(u, weights=weights[picked], minlength=len(counts))
        stats.append(
            [
                np.count_nonzero(counts),
                np.sort(counts)[-10:].sum() / len(picked),
                np.sort(mass)[-10:].sum() / mass.sum(),
            ]
        )
    return dict(
        draws=draws,
        percentiles=[2.5, 50, 97.5],
        values=dict(
            zip(
                ["accounts", "top10_count_share", "top10_weight_share"],
                np.percentile(stats, [2.5, 50, 97.5], axis=0).T.tolist(),
                strict=True,
            )
        ),
    )


def describe(z, excluded):
    assert z.rev.isin([0, 1]).all()
    a = z.groupby("account").agg(n=("rev", "size"), r=("rev", "sum"), w=("w", "sum"), wr=("wr", "sum"))
    total = a.sum()
    ans = f.gap.describe(z)
    ans["single_reverse_accounts"] = int((a.r == 1).sum())
    ans["top"] = {}
    for col in ("r", "wr", "n", "w"):
        ordered = a.sort_values(col, ascending=False, kind="stable")
        ans["top"][col] = {}
        for k in (1, 2, 5, 10, 17, 20):
            if k >= len(a) or ordered[col].iloc[k - 1] == 0:
                continue
            group = ordered.iloc[:k].sum()
            rem = total - group
            ans["top"][col][str(k)] = dict(
                counts=group.to_dict(),
                shares=(group / total).to_dict(),
                remaining_rate=float(rem.wr / rem.w),
                boundary_tie=bool(ordered[col].iloc[k - 1] == ordered[col].iloc[k]),
            )
        if col in ("r", "wr"):
            ans["half_" + col] = int(np.searchsorted(ordered[col].cumsum(), 0.5 * total[col]) + 1)
    ans["removed_17"] = a[a.index.isin(excluded)].sum().to_dict()
    return ans


def main():
    ref = json.loads(ex.OUT.read_text())
    scores, hashes = f.val_source()
    assert hashes == ref["ha50"] and f.gap.ha.ext.sha(f.gap.RAW) == ref["step0_sha256"]
    rows = f.bounds.restore("val")
    _, excluded, _ = ex.exclude(rows, scores)
    assert len(excluded) == 17
    pairs = f.far_pairs(rows, scores, min_gap=3)
    report = dict(ha50=hashes, step0_sha256=ref["step0_sha256"], results={})
    for mode in ("a995", "high", "paired"):
        _, mid = f.rule(rows, pairs[pairs.gap < 6], mode, 90)
        block = report["results"][mode] = {"all": describe(mid, excluded)}
        kept = mid[~mid.account.isin(excluded)]
        for lo, hi in [(3, 6), (3, 4), (4, 5), (5, 6)]:
            name = f"{lo}-{hi}"
            z = kept[kept.gap.between(lo, hi, inclusive="left")]
            stats = block[name] = describe(z, excluded)
            if name == "3-6":
                stats["shuffle"] = reference(z)
            expected = ref["results"][mode]["90"]["intermediate"][name]
            for key, v in expected.items():
                np.testing.assert_allclose(stats[key], v)
        print(mode, block["3-6"]["shuffle"])
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
