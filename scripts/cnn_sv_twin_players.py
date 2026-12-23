"""Same player, same notes, different chart versions. No Constant Speed toggles.

Use only the 40 named development charts. Step0 contains canonical classic
plays after deduplication across top-1k, top-10k and four random samples.
For each player and twin choose the smallest absolute time gap before looking
at ACC. For an account-level sensitivity analysis keep just the nearest
match over all twins. Exact one-sided sign and paired crossing tests are
adjusted across all 20 twins per outcome and window. They describe selected
players' retained scores, not randomized comparisons or typical SV effects.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cnn_sv_twins import keys  # noqa: E402
from scripts.cnn_sv_const_matched import stream  # noqa: E402

RUN = ROOT / "runs/cnn_p4"
DATA = ROOT / "data"
OUT = RUN / "sv_extreme/twin_players.json"
WINDOWS = {"24h": 1, "7d": 7, "30d": 30, "180d": 180, "any": None}
KEY = ["player_id", "beatmap_id", "timestamp"]


def get_twins():
    base = json.loads((RUN / "sv_const_audit/twins.json").read_text())
    f = pd.read_csv(RUN / "sv_filter/features.csv", index_col="beatmap_id")
    f = f.join(pd.read_csv(RUN / "input_od.csv", index_col="beatmap_id")[["od"]])
    twins = {r["sv"]: r["flat"] for r in base["candidates"]}
    ids = list(twins) + list(twins.values())
    assert len(set(ids)) == 40 and f.loc[ids].split.isin(["train", "val"]).all()
    for i, j in twins.items():
        assert keys(i) == keys(j)
        assert (
            f.loc[i, "od"] == f.loc[j, "od"] and f.loc[i, "split"] == f.loc[j, "split"]
        )
        assert f.loc[i, "big_changes"] > 0 and f.loc[j, "sv_range"] == 0
    return base, twins, ids


def get_plays(ids):
    merged = json.loads((DATA / "processed/step0_full_union.json").read_text())
    assert merged["rules"]["dedupe_key"] == KEY
    assert set(merged["inputs"]) == {"1k", "10k", "randommerge"}
    plays = pd.read_parquet(
        DATA / "processed/step0_full.parquet",
        filters=[("beatmap_id", "in", ids)],
        columns=[*KEY, "loss", "source_first", "n_sources"],
    )
    assert not plays.duplicated(KEY).any() and set(plays.beatmap_id) == set(ids)
    plays["acc"] = 1 - np.exp(plays.loss.astype(float))
    assert plays.acc.between(0, 1).all()
    return plays


def raw_plain(paths, selected):
    """Only no-mod stable scores, keyed to step0. Recompute the smoothed ACC."""
    for path, legacy in paths:
        with stream(path) as source:
            for line in source:
                if not line.startswith(b"INSERT INTO "):
                    continue
                for row in line.split(b" VALUES (", 1)[1].rstrip()[:-2].split(b"),("):
                    if legacy:
                        if row.split(b",", 2)[1] not in selected:
                            continue
                        r = row.split(b",")
                        if r[13] != b"0":
                            continue
                        uid, bid, ts = int(r[2]), int(r[1]), r[14]
                        total = sum(int(v) for v in r[6:12])
                        num = sum(
                            int(r[k]) * v
                            for k, v in [
                                (10, 300),
                                (8, 300),
                                (11, 200),
                                (7, 100),
                                (6, 50),
                            ]
                        )
                    else:
                        if row.split(b",", 4)[3] not in selected:
                            continue
                        tail = row.rsplit(b",", 7)
                        head = tail[0].split(b",", 12)
                        if tail[2] == b"NULL" or head[2] != b"3":
                            continue
                        data = json.loads(head[12][1:-1].replace(b'\\"', b'"'))
                        if [m["acronym"] for m in data["mods"]] != ["CL"]:
                            continue
                        uid, bid, ts = int(head[1]), int(head[3]), tail[5]
                        stats = data["statistics"]
                        total = sum(stats.values())
                        num = sum(
                            stats.get(k, 0) * v
                            for k, v in [
                                ("perfect", 300),
                                ("great", 300),
                                ("good", 200),
                                ("ok", 100),
                                ("meh", 50),
                            ]
                        )
                    if total:
                        yield (
                            uid,
                            bid,
                            ts[1:-1].decode(),
                            (num + 250) / (300 * (total + 1)),
                            total,
                        )


def verified_plain(plays, ids, sql_dir):
    raw = DATA / "raw"
    paths = [
        (next(raw.glob("extracted_10k/*/osu_scores_mania_high.sql")), True),
        (next(raw.glob("extracted/*/osu_scores_mania_high.sql")), True),
        (next(raw.glob("extracted/*/scores.sql")), False),
    ]
    archives = sorted(raw.glob("*mania_random*.tar.bz2"))
    assert len(archives) == 4
    for archive in archives:
        file = sql_dir / (archive.name.split(".")[0] + ".sql") if sql_dir else archive
        if file.suffix == ".sql":
            with file.open("rb") as f:
                f.seek(-512, 2)
                if b"Dump completed" not in f.read():
                    raise ValueError(f"Incomplete SQL export {file}")
        paths.append((file, False))
    found = pd.DataFrame(
        raw_plain(paths, {str(i).encode() for i in ids}),
        columns=[*KEY, "raw_acc", "judgements"],
    )
    found["timestamp"] = pd.to_datetime(found.timestamp)
    checked = plays.merge(
        found.drop_duplicates(), on=KEY, how="inner", validate="one_to_many"
    )
    checked = checked[(checked.acc - checked.raw_acc).abs() < 1e-7]
    return checked.drop_duplicates(KEY, keep=False)


def matches(plays, twins):
    x = plays[plays.beatmap_id.isin(twins)].copy()
    x["sv"] = x.beatmap_id
    y = plays[~plays.beatmap_id.isin(twins)].copy()
    y["sv"] = y.beatmap_id.map({j: i for i, j in twins.items()})
    pairs = x.merge(y, on=["player_id", "sv"], suffixes=["_sv", "_flat"])
    pairs["days"] = (
        pairs.timestamp_sv - pairs.timestamp_flat
    ).abs().dt.total_seconds() / 86400
    # Tie break on timestamps and chart ID only. Keep pre-filter order in all sensitivity analyses.
    return pairs.sort_values(
        ["days", "timestamp_sv", "timestamp_flat", "sv"]
    ).drop_duplicates(["player_id", "sv"])


def tail(k, n):
    if n == 0:
        return 1.0
    # Clip below the JSON reporting floor, including underflow in very large samples.
    return max(1e-300, float(binom.sf(k - 1, n, 0.5)))


def summary(p, *, test=False):
    diff = (p.acc_flat - p.acc_sv) * 100
    up = int((diff > 0).sum())
    down = int((diff < 0).sum())
    flat = int(((p.acc_flat >= 0.965) & (p.acc_sv < 0.965)).sum())
    sv = int(((p.acc_flat < 0.965) & (p.acc_sv >= 0.965)).sum())
    r = dict(
        n=len(p),
        users=p.player_id.nunique(),
        twins=p.sv.nunique(),
        sv_lower=up,
        sv_higher=down,
        ties=len(p) - up - down,
        only_flat=flat,
        only_sv=sv,
    )
    if len(p):
        r.update(
            sv_mean=float(p.acc_sv.mean()) * 100,
            flat_mean=float(p.acc_flat.mean()) * 100,
            gap_mean=float(diff.mean()),
            gap_median=float(diff.median()),
            median_days=float(p.days.median()),
        )
    if test:
        assert r["users"] == len(p)
        r.update(sign_p=tail(up, up + down), crossing_p=tail(flat, flat + sv))
    return r


def by_window(p, twins):
    results = []
    for i, j in twins.items():
        z = p[p.sv == i]
        results.append(dict(sv=i, flat=j, **summary(z, test=True)))
    counts = {}
    for key in ["sign_p", "crossing_p"]:
        adjusted = 0
        for n, row in enumerate(sorted(results, key=lambda r: r[key])):
            adjusted = min(1.0, max(adjusted, row[key] * (len(results) - n)))
            row[key + "_holm"] = adjusted
        counts[key] = sum(r[key + "_holm"] <= 0.05 for r in results)
    users = p.drop_duplicates("player_id")
    return dict(
        pairs=summary(p),
        one_per_user=summary(users, test=True),
        sv_earlier=summary(p[p.timestamp_sv < p.timestamp_flat]),
        flat_earlier=summary(p[p.timestamp_sv > p.timestamp_flat]),
        holm_significant=counts,
        by_twin=results,
    )


def report(plays, twins):
    p = matches(plays, twins)
    return dict(
        plays=len(plays),
        windows={
            key: by_window(p if days is None else p[p.days <= days], twins)
            for key, days in WINDOWS.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sql-dir", type=Path, help="Directory of extracted random SQL exports"
    )
    parser.add_argument(
        "--step0-only",
        action="store_true",
        help="Skip the raw SQL sensitivity analysis",
    )
    args = parser.parse_args()
    base, twins, ids = get_twins()
    plays = get_plays(ids)
    out = dict(
        protocol=dict(
            plays="step0_full, canonical CL with optional MR/SD/PF. No CS.",
            paired="Minimum time gap per user per chart twin, break ties on timestamps then SV chart ID. Calendar windows are inclusive absolute elapsed days, not fixed segments.",
            effect="Smoothed ACC difference in percentage points: unmodified-scroll chart minus SV chart. All eligible retained scores irrespective of accuracy and play count.",
            tests="Exact one-sided sign test excluding ties and exact one-sided McNemar on 96.5% discordances. Holm across 20 comparisons per outcome, window and cohort separately. P-values below 1e-300 shown at floor.",
            inference="All scores are observational. Players may appear in several twins. Aggregate tests keep the nearest twin per player. Only the 40 development charts are accessed.",
        ),
        fixed180_p4=base["all"],
        source_first={
            str(k): int(v) for k, v in plays.source_first.value_counts().items()
        },
        multiple_sources=int((plays.n_sources > 1).sum()),
    )
    out["canonical"] = report(plays, twins)
    p = matches(plays, twins)
    month = p[p.days <= 30]
    in_band = month[
        month.acc_sv.between(0.9, 0.995) & month.acc_flat.between(0.9, 0.995)
    ]
    out["sensitivity_30d"] = dict(
        both_90_to_99_5=summary(in_band),
        both_at_least_two_plays=summary(
            matches(
                plays[
                    plays.groupby(["player_id", "beatmap_id"]).timestamp.transform(
                        "size"
                    )
                    >= 2
                ],
                twins,
            ).query("days<=30")
        ),
    )
    print(
        out["canonical"]["windows"]["30d"]["pairs"], out["sensitivity_30d"], flush=True
    )
    if not args.step0_only:
        plain = verified_plain(plays, ids, args.sql_dir)
        out["plain_stable"] = report(plain, twins)
        out["protocol"]["plain_stable"] = (
            "Raw stable legacy bitmask zero or matching legacy-ID modern CL-only. Recompute judgement-based ACC and require agreement with step0 before pairing."
        )
        print(out["plain_stable"]["windows"]["30d"]["pairs"], flush=True)
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
