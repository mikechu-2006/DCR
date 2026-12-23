"""Check visibility of Constant Speed in unprocessed mania scores.

No ACC, judgement counts, player names or P4 outcome labels are used. Only
aggregates and per-chart counts are written. Use --sql-dir for already
extracted random_* score tables, otherwise stream the compressed archives.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tarfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "runs/cnn_p4/sv_const_audit"
ACRONYM = re.compile(rb'"acronym"\s*:\s*"([^"]+)"')


def count(file):
    records = blocks = legacy = cs_total = 0
    predicate, native = [], []
    for line in file:
        if line.startswith(b"-- WHERE:"):
            predicate.append(line.strip().decode())
        if not line.startswith(b"INSERT INTO "):
            continue
        if not line.startswith(
            b"INSERT INTO \x60scores\x60 VALUES ("
        ) or not line.rstrip().endswith(b");"):
            raise ValueError("Unexpected statement")
        blocks += 1
        for row in line.split(b" VALUES (", 1)[1].rstrip()[:-2].split(b"),("):
            records += 1
            tail = row.rsplit(b",", 7)
            if len(tail) != 8:
                raise ValueError("Invalid SQL row")
            possible = b"CS" in tail[0]
            if tail[2] != b"NULL" and not possible:
                legacy += 1
                continue
            header = tail[0].split(b",", 12)
            if len(header) != 13 or header[2] != b"3" or header[5:7] != [b"1", b"1"]:
                raise ValueError("Unexpected mode, ranked or preserve flag")
            data = header[12].replace(b'\\"', b'"')
            mods = tuple(sorted(ACRONYM.findall(data)))
            if len(mods) != data.count(b'"acronym"') or data.count(b'"mods"') != 1:
                raise ValueError("Unexpected mod encoding")
            cs = b"CS" in mods
            if cs:
                cs_total += 1
                parsed = json.loads(data[1:-1])
                assert "CS" in {mod["acronym"] for mod in parsed["mods"]}
            if tail[2] != b"NULL":
                legacy += 1
            if tail[2] == b"NULL" or cs:
                native.append(
                    (
                        int(header[0]),
                        int(header[1]),
                        int(header[3]),
                        cs,
                        tail[2] == b"NULL",
                        tail[-1] != b"NULL",
                        b"CL" in mods,
                        tail[1] != b"NULL",
                        b"+".join(mods).decode() if cs else "",
                        tail[5][1:8].decode(),
                        all(m in (b"CS", b"CL", b"MR", b"SD", b"PF") for m in mods),
                    )
                )
    if not records:
        raise ValueError("No scores")
    data = pd.DataFrame(
        native,
        columns=[
            "sid",
            "user",
            "beatmap_id",
            "cs",
            "no_legacy",
            "build",
            "classic",
            "pp",
            "mods",
            "month",
            "basic_mods",
        ],
    )
    assert len(data[data.no_legacy]) + legacy == records
    assert int(data.cs.sum()) == cs_total
    snap = dict(
        predicate=predicate,
        rows=records,
        statements=blocks,
        cs=cs_total,
        without_legacy_id=records - legacy,
        cs_accounts=int(data[data.cs].user.nunique()),
    )
    return snap, data


def scan(path):
    if path.suffix == ".sql":
        with path.open("rb") as source:
            return count(source)
    result = None
    with subprocess.Popen(["bzip2", "-dc", str(path)], stdout=subprocess.PIPE) as proc:
        with tarfile.open(
            fileobj=proc.stdout, mode="r|", bufsize=1024 * 512
        ) as archive:
            for item in archive:
                if item.isfile() and Path(item.name).name == "scores.sql":
                    with archive.extractfile(item) as source:
                        result = count(source)
        while proc.stdout.read(1024 * 512):
            pass
        if proc.wait() != 0 or result is None:
            raise ValueError("Error reading archive")
    return result


def within_account_month(native, dev):
    """Compare the same accounts in the same month. Never match on performance."""
    data = native[["user", "beatmap_id", "month", "cs"]].join(
        dev[["sv_rate", "sv_range", "pulses"]], on="beatmap_id", how="inner"
    )
    flat = (data.pulses <= 1) & (data.sv_range == 0)
    frequent = data.sv_rate >= 1
    assert not (frequent & flat).any()
    selected = data[frequent | flat].copy()
    selected["frequent"] = selected.sv_rate >= 1
    cells = selected.groupby(["user", "month", "frequent", "beatmap_id"]).cs.max()
    rates = cells.groupby(level=["user", "month", "frequent"]).mean().unstack()
    both = rates.reindex(columns=[False, True]).dropna()
    # Every account has equal weight, as does each qualifying month within it.
    by_user = both.groupby(level="user").mean()
    diff = by_user[True] - by_user[False]
    if not len(diff):
        return {"users": 0}
    rng = np.random.default_rng(180)
    sample = np.concatenate(
        [rng.choice(diff.to_numpy(), size=(100, len(diff))).mean(1) for _ in range(50)]
    )
    return dict(
        users=len(by_user),
        months=len(both),
        any_cs=int((by_user.max(axis=1) > 0).sum()),
        higher=int((diff > 0).sum()),
        lower=int((diff < 0).sum()),
        flat=float(by_user[False].mean()),
        frequent=float(by_user[True].mean()),
        difference=float(diff.mean()),
        account_ci=np.quantile(sample, [0.025, 0.975]).tolist(),
    )


def coverage(label, native, features):
    people = (
        native.groupby(["beatmap_id", "user"]).cs.agg(["sum", "size"]).reset_index()
    )
    people["used"] = people["sum"] > 0
    people["mixed"] = people.used & (people["sum"] < people["size"])
    users = people.groupby("user").used.agg(["sum", "size"])
    people["alternates"] = people.user.isin(
        users.index[(users["sum"] > 0) & (users["sum"] < users["size"])]
    )
    people["cs_alt"] = people.used & people.alternates
    stats = people.groupby("beatmap_id").agg(
        users=("user", "size"),
        cs_users=("used", "sum"),
        mixed_users=("mixed", "sum"),
        alternating_users=("alternates", "sum"),
        cs_alt=("cs_alt", "sum"),
        rows=("size", "sum"),
        cs_rows=("sum", "sum"),
    )
    positive = native[native.cs]
    print(
        label,
        "CS",
        len(positive),
        "users",
        positive.user.nunique(),
        "charts",
        positive.beatmap_id.nunique(),
        flush=True,
    )
    group = dict(
        rows=len(native),
        cs=len(positive),
        users=int(native.user.nunique()),
        cs_users=int(positive.user.nunique()),
        cs_charts=int(positive.beatmap_id.nunique()),
        cs_pp_nonnull=int(positive.pp.sum()),
        cs_with_classic=int(positive.classic.sum()),
        cs_without_build=int((~positive.build).sum()),
        mixed_user_chart_cells=int(people.mixed.sum()),
        top_user_cs_rows=int(positive.user.value_counts().max())
        if len(positive)
        else 0,
        top5_user_cs_rows=int(positive.user.value_counts().iloc[:5].sum()),
        months=dict(sorted(Counter(positive.month).items())),
        cs_combos=dict(Counter(positive.mods).most_common(12)),
    )
    if label == "native":
        dev = features.join(stats, how="left").fillna(0)
        cols = list(stats.columns)
        dev[cols] = dev[cols].astype(int)
        dev.to_csv(OUT / "development_counts.csv")
        group["dev"] = {}
        for name, p in [
            ("all", dev),
            ("train", dev[dev.split == "train"]),
            ("val", dev[dev.split == "val"]),
            ("flat", dev[(dev.pulses <= 1) & (dev.sv_range == 0)]),
            ("freq", dev[dev.sv_rate >= 1]),
            ("exposed", dev[dev.exposure_1s >= 0.35]),
        ]:
            group["dev"][name] = dict(
                charts=len(p),
                observed=int((p.users > 0).sum()),
                n20=int((p.users >= 20).sum()),
                n100=int((p.users >= 100).sum()),
                any=int((p.cs_users > 0).sum()),
                ge2=int((p.cs_users >= 2).sum()),
                ge5=int((p.cs_users >= 5).sum()),
                pairs=int(p.users.sum()),
                cs_pairs=int(p.cs_users.sum()),
                cs_rows=int(p.cs_rows.sum()),
                mixed=int(p.mixed_users.sum()),
            )
        group["examples"] = {
            str(i): {a: int(row[a]) for a in cols}
            for i, row in stats.iterrows()
            if i in (1087088, 1102580, 3617507, 4057358, 2160748, 1974394)
        }
        chart_users = people[people.beatmap_id.isin(dev.index)]
        counts = chart_users[chart_users.used].groupby("user").size()
        group["dev_users_with_cs"] = len(counts)
        group["dev_top5_cells"] = int(counts.nlargest(5).sum())
        # Restrict habitual use diagnostic to users observed on >=20 distinct dev charts.
        subset = chart_users.groupby("user").used.agg(["sum", "size"])
        eligible = subset[(subset["size"] >= 20) & (subset["sum"] > 0)]
        always = eligible[eligible["sum"] / eligible["size"] >= 0.8]
        group["habit_check"] = dict(
            cs_users_with_20_charts=len(eligible),
            users_over_80pct=len(always),
            positive_cells_over_80pct=int(always["sum"].sum()),
        )
        group["dev_mods"] = dict(
            Counter(
                native[native.cs & native.beatmap_id.isin(dev.index)].mods
            ).most_common(10)
        )
        base = native[
            native.build
            & (native.month >= "2024-01")
            & native.beatmap_id.isin(dev.index)
        ]
        group["within_account_month"] = {
            "all_mods": within_account_month(base, dev),
            "exclude_frequent_users": within_account_month(
                base[~base.user.isin(always.index)], dev
            ),
            "basic": within_account_month(base[base.basic_mods], dev),
        }
    return group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path)
    parser.add_argument("--top-only", action="store_true")
    args = parser.parse_args()
    top = next(RAW.glob("extracted/*/scores.sql"))
    tasks = [(top.parent.name, top)]
    if not args.top_only:
        archives = sorted(RAW.glob("*.tar.bz2"))
        assert len(archives) == 4
        for source in archives:
            name = source.name.split(".")[0]
            tasks.append(
                (name, args.sql_dir / (name + ".sql") if args.sql_dir else source)
            )
    OUT.mkdir(exist_ok=True, parents=True)
    report = {"snapshots": {}}
    tables = []
    for name, path in tasks:
        stats, table = scan(path)
        print(name, stats, flush=True)
        tables.append(table)
        report["snapshots"][name] = stats
    raw = pd.concat(tables, ignore_index=True)
    duplicate = raw.loc[raw.sid.duplicated(keep=False)]
    if (
        (
            duplicate.groupby("sid")[
                ["user", "beatmap_id", "cs", "no_legacy"]
            ].nunique()
            > 1
        )
        .any()
        .any()
    ):
        raise ValueError("Inconsistent repeated score")
    unique = raw.drop_duplicates("sid", keep="last")
    features = pd.read_csv(
        ROOT / "runs/cnn_p4/sv_filter/features.csv",
        usecols=["beatmap_id", "split", "sv_rate", "sv_range", "pulses", "exposure_1s"],
    ).set_index("beatmap_id")
    report["deduplicated_cs"] = int(unique.cs.sum())
    report["cs_with_legacy_id"] = int((unique.cs & ~unique.no_legacy).sum())
    modern = unique[unique.no_legacy]
    report["native"] = coverage(
        "native" if not args.top_only else "top", modern, features
    )
    report["raw_cs_total"] = int(raw.cs.sum())
    file = OUT / ("top.json" if args.top_only else "summary.json")
    file.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
