"""Recover standard classic HT/DT in the A995 train partition only."""

from pathlib import Path
import json
import os
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_mod_preview as preview, step0_preprocess as step0

p4 = preview.p4
ROOT = p4.RUN_DIR / "htdt"
LOCAL = ROOT / "private"
RAW = p4.ROOT / "data/raw"
TAG = 100_000_000
RATES = {1: 1.5, 2: 0.75}
KEY = ["user", "chart", "rate", "ts"]
DATES = ("20260713", "20260801", "20260901", "20261105")


def modern(path, users, charts):
    neutral = step0.parse_names(step0.NEUTRAL_MODS)
    for line in step0.iter_insert_lines(path):
        for row in line.split("VALUES", 1)[1].strip()[1:-2].split("),("):
            head = row.split(",", 12)
            if head[1] not in users or head[3] not in charts or head[2].strip("'") != "3":
                continue
            parts = head[12].rsplit(",", step0.N_TAIL)
            data = json.loads(parts[0].strip().strip("'").replace('\\"', '"'))
            mods = data.get("mods", [])
            canon = step0.canonicalize(frozenset(m["acronym"] for m in mods), neutral)
            key = 1 if canon == {"CL", "DT"} else 2 if canon == {"CL", "HT"} else 0
            if not key:
                continue
            if any(m.get("settings", {}).get("speed_change", RATES[key]) != RATES[key] for m in mods):
                continue
            stats = data["statistics"]
            total = sum(stats.values())
            if total:
                loss = step0.loss_of(sum(stats.get(c, 0) * v for c, v in step0.CLASSIC), total)
                yield (
                    int(head[1]),
                    int(head[3]),
                    key,
                    parts[5].strip("'"),
                    loss,
                    int(parts[2]) if parts[2].isdigit() else -1,
                )


def source(path, ref):
    users, charts = set(map(str, ref.user.unique())), set(map(str, ref.chart.unique()))
    rows = list(modern(path / "scores.sql", users, charts)) if (path / "scores.sql").exists() else []
    modern_n = len(rows)
    seen = {x[-1] for x in rows if x[-1] >= 0}
    users, charts = {x.encode() for x in users}, {x.encode() for x in charts}
    with (path / "osu_scores_mania_high.sql").open("rb") as stream:
        for line in stream:
            if not line.startswith(b"INSERT INTO"):
                continue
            for row in line.split(b"VALUES (", 1)[1].rstrip(b");\n").split(b"),("):
                sid, chart, user, rest = row.split(b",", 3)
                if user not in users or chart not in charts:
                    continue
                f = rest.split(b",")
                kind = int(f[10]) & ~preview.NEUTRAL
                if kind not in (64, 256) or int(sid) in seen:
                    continue
                a, b, c, m, g, k = map(int, f[3:9])
                n = a + b + c + m + g + k
                if n:
                    loss = step0.loss_of(50 * a + 100 * b + 300 * (g + c) + 200 * k, n)
                    rows.append(
                        (
                            int(user),
                            int(chart),
                            1 if kind == 64 else 2,
                            f[11].strip(b"'").decode(),
                            loss,
                            int(sid),
                        )
                    )
    df = pd.DataFrame(rows, columns=KEY + ["loss", "sid"]).drop(columns="sid")
    df["ts"] = pd.to_datetime(df.ts)
    df["loss"] = df.loss.astype("float32")
    print(path.name, modern_n, len(df) - modern_n, flush=True)
    return df, dict(modern=modern_n, legacy_extra=len(df) - modern_n)


def random_source(date, ref):
    stem = f"{date[:4]}_{date[4:6]}_{date[6:]}_performance_mania_random_10000"
    existing = LOCAL / stem / stem
    if all((existing / f).exists() for f in ("scores.sql", "osu_scores_mania_high.sql")):
        return source(existing, ref)
    with TemporaryDirectory(dir=LOCAL) as temp:
        with tarfile.open(RAW / (stem + ".tar.bz2"), "r|bz2") as tar:
            for member in tar:
                if (
                    member.name in (stem + "/scores.sql", stem + "/osu_scores_mania_high.sql")
                    and member.isfile()
                ):
                    tar.extract(member, temp, filter="data")
        return source(Path(temp) / stem, ref)


def best(plays, first):
    rows = plays.sort_values(["source", "loss"]).drop_duplicates(KEY).copy()
    rows["seg"] = ((rows.ts - rows.user.map(first)) // preview.WINDOW).astype("int32")
    usable = rows[rows.seg >= 0]
    unique = usable.groupby(["user", "seg", "chart", "rate"]).loss.agg(["size", "min"]).reset_index()
    loss = unique["min"].astype(float)
    keep = unique[(unique["size"] >= 2) & (loss < np.log1p(-0.90)) & (loss >= np.log1p(-0.995))].copy()
    counts = dict(
        plays=len(plays),
        unique=len(rows),
        pre_anchor=int((rows.seg < 0).sum()),
        records=len(keep),
        dt=int((keep.rate == 1).sum()),
        ht=int((keep.rate == 2).sum()),
        accounts=keep.user.nunique(),
    )
    return keep.rename(columns={"min": "loss", "size": "n_plays"}), counts


def main():
    os.umask(0o077)
    LOCAL.mkdir(parents=True, exist_ok=True)
    ref, first = preview.reference()
    assert list(json.loads((preview.ROOT / "step0_randommerge.json").read_text())["inputs"]) == list(DATES)
    info, frames = {}, []
    for rank, name in enumerate(("1k", "10k", *DATES)):
        if name == "10k":
            df, meta = source(preview.RAW.parent, ref)
        elif name == "1k":
            df, meta = source(next((RAW / "extracted").glob("*_top_1000")), ref)
        else:
            df, meta = random_source(name, ref)
        info[name] = meta
        frames.append(df.assign(source=rank))
    out = dict(sources=info)
    for name, batch in [
        ("top10k", frames[1:2]),
        ("top", frames[:2]),
        ("randommerge", frames[2:]),
        ("full", frames),
    ]:
        rows, out[name] = best(pd.concat(batch, ignore_index=True), first)
        print(name, out[name], flush=True)
    assert out["top10k"]["records"] == 45471 and out["full"]["records"] > out["top"]["records"]
    assert rows.user.isin(ref.user).all() and rows.chart.isin(ref.chart).all() and ref.chart.max() < TAG
    rows.to_parquet(LOCAL / "mods.parquet", index=False)
    (ROOT / "sources.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
