"""Within-chart raw accuracy comparisons for development charts. Aggregates only."""

from pathlib import Path
import argparse
import json
import subprocess
import pandas as pd
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/cnn_p4/sv_const_audit"
RAW = ROOT / "data/raw"


@contextmanager
def stream(source):
    if source.suffix == ".sql":
        with source.open("rb") as file:
            yield file
    else:
        with subprocess.Popen(
            ["tar", "-xOjf", str(source), source.name.split(".")[0] + "/scores.sql"],
            stdout=subprocess.PIPE,
        ) as proc:
            yield proc.stdout
            if proc.wait():
                raise ValueError("Cannot extract scores")


def read(source, selected):
    with stream(source) as file:
        for line in file:
            if not line.startswith(b"INSERT INTO "):
                continue
            for row in line.split(b" VALUES (", 1)[1].rstrip()[:-2].split(b"),("):
                if row.split(b",", 4)[3] not in selected:
                    continue
                tail = row.rsplit(b",", 7)
                if tail[2] != b"NULL" or tail[7] == b"NULL":
                    continue
                header = tail[0].split(b",", 12)
                if header[8] != b"1":
                    continue
                data = json.loads(header[12][1:-1].replace(b'\\"', b'"'))
                mods = data["mods"]
                cs = any(m["acronym"] == "CS" for m in mods)
                other = tuple(
                    sorted(
                        json.dumps(m, sort_keys=True)
                        for m in mods
                        if m["acronym"] != "CS"
                    )
                )
                yield (
                    int(header[0]),
                    int(header[1]),
                    int(header[3]),
                    cs,
                    other,
                    float(header[9]),
                    tail[5][1:-1].decode(),
                )


def describe(p):
    if not len(p):
        return {"n": 0}
    diff = (p.acc_on - p.acc_off) * 100
    return dict(
        n=len(p),
        players=p.user.nunique(),
        charts=p.beatmap_id.nunique(),
        median_hours=float(p.hours.median()),
        later=int((p.date_on > p.date_off).sum()),
        more=int((diff > 0).sum()),
        median=float(diff.median()),
        avg=float(diff.mean()),
        account_avg=float(diff.groupby(p.user).mean().mean()),
        chart_avg=float(diff.groupby(p.beatmap_id).mean().mean()),
        over965=int(((p.acc_on >= 0.965) & (p.acc_off < 0.965)).sum()),
        under965=int(((p.acc_on < 0.965) & (p.acc_off >= 0.965)).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql-dir", type=Path)
    args = parser.parse_args()
    f = pd.read_csv(OUT / "development_counts.csv", index_col="beatmap_id").query(
        "cs_users>=1"
    )
    selected = {str(i).encode() for i in f.index}
    sources = [next(RAW.glob("extracted/*/scores.sql"))] + [
        args.sql_dir / (p.name.split(".")[0] + ".sql") if args.sql_dir else p
        for p in sorted(RAW.glob("*random*.tar.bz2"))
    ]
    data = pd.DataFrame(
        (v for source in sources for v in read(source, selected)),
        columns=["sid", "user", "beatmap_id", "cs", "other", "acc", "date"],
    ).drop_duplicates("sid")
    assert data.acc.between(0, 1).all()
    data["date"] = pd.to_datetime(data.date)
    pairs = data[data.cs].merge(
        data[~data.cs], on=["user", "beatmap_id", "other"], suffixes=("_on", "_off")
    )
    pairs["hours"] = (pairs.date_on - pairs.date_off).abs().dt.total_seconds() / 3600
    pairs = (
        pairs.sort_values(["hours", "sid_on", "sid_off"])
        .drop_duplicates(["user", "beatmap_id"])
        .join(f, on="beatmap_id")
    )
    report = {}
    for key, sub in [
        ("all", pairs),
        ("30days", pairs[pairs.hours <= 720]),
        ("7days", pairs[pairs.hours <= 168]),
        ("7days_first", pairs[(pairs.hours <= 168) & (pairs.date_on < pairs.date_off)]),
        ("7days_later", pairs[(pairs.hours <= 168) & (pairs.date_on > pairs.date_off)]),
        ("7days_no_other", pairs[(pairs.hours <= 168) & (pairs.other.str.len() == 0)]),
        ("1day", pairs[pairs.hours <= 24]),
        ("1hour", pairs[pairs.hours <= 1]),
        ("no_other", pairs[pairs.other.str.len() == 0]),
    ]:
        groups = {
            "freq": sub[sub.sv_rate >= 1],
            "flat": sub[(sub.sv_range == 0) & (sub.pulses <= 1)],
            "all": sub,
            "old_group": sub[sub.exposure_1s >= 0.35],
            "moderate": sub[(sub.exposure_1s > 0) & (sub.exposure_1s < 0.35)],
            "high": sub[sub.exposure_1s >= 0.75],
        }
        report[key] = {k: describe(p) for k, p in groups.items()}
        print(key, report[key]["freq"], report[key]["flat"])
    (OUT / "matched.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
