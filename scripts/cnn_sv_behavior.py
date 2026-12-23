"""Observed Constant Speed use on P4 development charts only.

Raw CS usage is a chart-level auxiliary signal. Do not use matched score
outcomes to select charts. These observations are neither a random sample of
attempts nor independent of the players represented in the P4 corpus.
No individual identifiers or accuracy values are saved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cnn_sv_const_matched import RAW, read, describe  # noqa: E402

RUN = ROOT / "runs/cnn_p4"
OUT = RUN / "sv_extreme"


def load_scores(features, sql_dir):
    # read() filters by chart before decoding JSON or ACC and retains passes
    # without legacy_score_id, with build_id. A modern-client proxy only.
    ids = {str(i).encode() for i in features.index}
    sources = [next(RAW.glob("extracted/*/scores.sql"))]
    for path in sorted(RAW.glob("*random*.tar.bz2")):
        sources.append(
            sql_dir / (path.name.split(".")[0] + ".sql") if sql_dir else path
        )
    assert len(sources) == 5
    data = pd.DataFrame(
        (r for source in sources for r in read(source, ids)),
        columns=["sid", "user", "beatmap_id", "cs", "other", "acc", "date"],
    )
    duplicates = data[data.sid.duplicated(keep=False)]
    if (
        (duplicates.groupby("sid")[["user", "beatmap_id", "cs"]].nunique() > 1)
        .any()
        .any()
    ):
        raise ValueError("Inconsistent score across snapshots")
    data = data.drop_duplicates("sid").copy()
    data["date"] = pd.to_datetime(data.date)
    assert data.acc.between(0, 1).all() and data.beatmap_id.isin(features.index).all()
    return data[data.date >= "2024-01-01"].copy()


def usage(cells, features):
    """Compute chart-level counts and personal baselines using no score fields.

    Train-only reference = constant SV value, at most one pulse. Hold each
    reference chart itself out when calculating its own baseline. One pseudo
    chart with the remaining training reference rate stabilizes sparse users.
    """
    ref = features.index[
        (features.split == "train") & (features.sv_range == 0) & (features.pulses <= 1)
    ]
    ref_cell = cells.beatmap_id.isin(ref)
    used_ref = ref_cell & cells.cs
    n = ref_cell.groupby(cells.user).transform("sum") - ref_cell.astype(int)
    k = used_ref.groupby(cells.user).transform("sum") - used_ref.astype(int)
    count = ref_cell.sum() - ref_cell.groupby(cells.beatmap_id).transform("sum")
    successes = used_ref.sum() - used_ref.groupby(cells.beatmap_id).transform("sum")
    if not (count > 0).all():
        raise ValueError("Missing training reference observations")
    p = (k + successes / count) / (n + 1)
    eligible = (n >= 5) & (k == 0)
    table = cells.assign(eligible=eligible, support=eligible & cells.cs, expected=p)
    sums = table.groupby("beatmap_id").agg(
        users=("user", "size"),
        cs_users=("cs", "sum"),
        eligible_users=("eligible", "sum"),
        cs_support=("support", "sum"),
        cs_expected=("expected", "sum"),
    )
    out = features[["split"]].join(sums).fillna(0)
    out["cs_excess"] = out.cs_users - out.cs_expected
    out["cs_lift"] = out.cs_excess / (out.users + 20)
    assert (out.cs_support <= out.cs_users).all() and (
        out.cs_support <= out.eligible_users
    ).all()
    return out


def matched(data):
    # One pair per player and chart. JSON settings of all other mods must agree.
    pairs = data[data.cs].merge(
        data[~data.cs], on=["user", "beatmap_id", "other"], suffixes=("_on", "_off")
    )
    pairs["hours"] = (pairs.date_on - pairs.date_off).abs().dt.total_seconds() / 3600
    pairs = (
        pairs[pairs.hours <= 168]
        .sort_values(["hours", "sid_on", "sid_off"])
        .drop_duplicates(["user", "beatmap_id"])
    )
    on = pairs.acc_on >= 0.965
    off = pairs.acc_off >= 0.965
    counts = (
        pairs.assign(win=pairs.acc_on > pairs.acc_off, over=on & ~off, under=~on & off)
        .groupby("beatmap_id")
        .agg(
            match7=("user", "size"),
            win7=("win", "sum"),
            over965=("over", "sum"),
            under965=("under", "sum"),
        )
    )
    return counts, pairs


def summary(features, table, pairs, monthly):
    result = {}
    flat = features.index[(features.sv_range == 0) & (features.pulses <= 1)]
    for split in ("train", "val", "all"):
        part = features[features.split == split] if split != "all" else features
        base = (
            monthly[monthly.beatmap_id.isin(part.index.intersection(flat))]
            .groupby(["user", "month"])
            .cs.mean()
        )
        bins = {
            "all": part.index,
            "flat": part.index.intersection(flat),
            "events_ge1": part.index[part.sv_rate >= 1],
        }
        for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, np.inf), (4, np.inf)]:
            bins[f"active_{lo}_{hi}"] = part.index[
                (part.big_active_rate >= lo)
                & (part.big_active_rate < hi)
                & (part.big_active > 0)
            ]
        for code, idx in bins.items():
            f = table.loc[idx]
            s = {
                k: int(f[k].sum())
                for k in ["users", "cs_users", "eligible_users", "cs_support"]
            }
            s.update(
                charts=len(f),
                observed=int((f.users > 0).sum()),
                with_cs=int((f.cs_users > 0).sum()),
                support1=int((f.cs_support > 0).sum()),
                support2=int((f.cs_support >= 2).sum()),
                excess=float(f.cs_excess.sum()),
            )
            paired = pairs[pairs.beatmap_id.isin(idx)]
            s["matched"] = describe(paired)
            # Same account, same month, equal weight for each account and month within it.
            if code not in ("all", "flat"):
                selected = (
                    monthly[monthly.beatmap_id.isin(idx)]
                    .groupby(["user", "month"])
                    .cs.mean()
                )
                rates = pd.concat(
                    [base.rename("flat"), selected.rename("selected")], axis=1
                ).dropna()
                per = rates.groupby(level="user").mean()
                if len(per):
                    rng = np.random.default_rng(180)
                    diff = (per.selected - per.flat).to_numpy()
                    boot = np.concatenate(
                        [
                            rng.choice(diff, size=(100, len(per))).mean(axis=1)
                            for _ in range(20)
                        ]
                    )
                    s["within_account_month"] = dict(
                        users=len(per),
                        months=len(rates),
                        flat=float(per.flat.mean()),
                        selected=float(per.selected.mean()),
                        delta=float(diff.mean()),
                        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                        higher=int((per.selected > per.flat).sum()),
                        lower=int((per.selected < per.flat).sum()),
                    )
            result[f"{split}_{code}"] = s
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path)
    args = parser.parse_args()
    features = pd.read_csv(RUN / "sv_filter/features.csv", index_col="beatmap_id")
    assert features.index.is_unique and features.split.value_counts().to_dict() == dict(
        train=10993, val=2113
    )
    data = load_scores(features, args.sql_dir)
    print("Development scores", len(data), int(data.cs.sum()), flush=True)
    cells = data.groupby(["beatmap_id", "user"], as_index=False).cs.max()
    counts = usage(cells, features)
    matches, pairs = matched(data)
    table = counts.join(matches).fillna(0)
    for key in [
        "users",
        "cs_users",
        "eligible_users",
        "cs_support",
        "match7",
        "win7",
        "over965",
        "under965",
    ]:
        table[key] = table[key].astype("int64")
    assert (table.match7 <= table.cs_users).all()
    assert (table.win7 <= table.match7).all() and (
        table.over965 + table.under965 <= table.match7
    ).all()
    monthly = (
        data.assign(month=data.date.dt.to_period("M"))
        .groupby(["beatmap_id", "user", "month"], as_index=False)
        .cs.max()
    )
    report = summary(features, table, pairs, monthly)
    OUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(OUT / "behavior.csv")
    (OUT / "behavior_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["all_all"], flush=True)


if __name__ == "__main__":
    main()
