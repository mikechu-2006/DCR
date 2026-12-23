"""Count candidate train records/pairs in a single top10k legacy snapshot.

Run from the DCR repository root with python -B scripts/cnn_sv35_mod_preview.py.
No eval scores, materialized splits, model predictions or fitting. All pair counts
are unweighted. This preview does not combine other snapshots or change the
base chart SV35 filter. Restrict to timestamps on/after the old player anchor.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4  # noqa: E402

ROOT = p4.ROOT / "data/processed"
RAW = p4.ROOT / ("data/raw/extracted_10k/2026_09_01_performance_mania_top_10000/osu_scores_mania_high.sql")
WINDOW = pd.Timedelta(days=180)
SEG = ["user", "seg"]
NEUTRAL = 32 | 16384 | 1073741824  # SD, PF, MR
MODS = {64: "DT", 256: "HT"}


def reference():
    data = p4.load_records("train")
    rows = data.rename(columns={"player_id_base": "user", "beatmap_id": "chart", "player_seg": "seg"})
    assert rows.split.eq("train").all()
    minima = []
    users = rows.user.unique()
    for batch in pq.ParquetFile(ROOT / "step0_full.parquet").iter_batches(
        batch_size=500000, columns=["player_id", "timestamp"]
    ):
        block = batch.to_pandas()
        minima.append(block.loc[block.player_id.isin(users)].groupby("player_id").timestamp.min())
    first = pd.concat(minima).groupby(level=0).min()
    assert (((rows.timestamp - rows.user.map(first)) // WINDOW) == rows.seg).all()
    print("Reference", len(rows), rows.user.nunique(), rows.chart.nunique(), flush=True)
    return rows, first


def matching_plays(ref):
    # SQL layout and classic smoothed ACC as in scripts/step0_preprocess.py.
    users = {str(i).encode() for i in ref.user.unique()}
    charts = {str(i).encode() for i in ref.chart.unique()}
    with RAW.open("rb") as stream:
        for line in stream:
            if not line.startswith(b"INSERT INTO"):
                continue
            for row in line.split(b"VALUES (", 1)[-1].rstrip(b");\n").split(b"),("):
                _, chart, user, rest = row.split(b",", 3)
                if user not in users or chart not in charts:
                    continue
                fields = rest.split(b",")
                kind = int(fields[10]) & ~NEUTRAL
                if kind not in MODS:
                    continue
                a, b, d, m, g, k = map(int, fields[3:9])
                n = a + b + d + m + g + k
                if not n:
                    continue
                acc = (50 * a + 100 * b + 300 * (g + d) + 200 * k + 250) / (300 * (n + 1))
                yield (
                    int(user),
                    int(chart),
                    MODS[kind],
                    fields[11].strip(b"'").decode(),
                    np.float32(np.log1p(-acc)),
                )


def summarize(ref, data, name):
    base_counts = ref.groupby(SEG).size()
    print(name)
    for mod in MODS.values():
        part = data.loc[data["mod"].eq(mod)]
        counts = part.groupby(SEG).size()
        same_chart = len(part.merge(ref, on=SEG + ["chart"], validate="one_to_one"))
        cross = int((counts * base_counts.reindex(counts.index, fill_value=0)).sum())
        print(
            mod,
            dict(
                records=len(part),
                accounts=part.user.nunique(),
                charts=part.chart.nunique(),
                same_rate_pairs=int((counts * (counts - 1) // 2).sum()),
                same_chart_1x=same_chart,
                other_chart_1x=cross - same_chart,
            ),
        )
    both = data.groupby(SEG + ["mod"]).size().unstack(fill_value=0)
    print("DT-HT including same base chart", int((both.DT * both.HT).sum()))


def main():
    ref, first = reference()
    df = pd.DataFrame(matching_plays(ref), columns=["user", "chart", "mod", "ts", "loss"])
    df["seg"] = (pd.to_datetime(df.ts) - df.user.map(first)) // WINDOW
    print(
        "All",
        df.groupby("mod").size().to_dict(),
        "pre-anchor",
        df[df.seg < 0].groupby("mod").size().to_dict(),
    )
    key = ["user", "chart", "mod", "ts"]
    print(
        "Duplicate timestamps within rate",
        int(df.duplicated(key).sum()),
        "before adding rate to key",
        int(df.duplicated(["user", "chart", "ts"]).sum()),
    )
    df = df.sort_values("loss", kind="stable").drop_duplicates(key)
    groups = df[df.seg >= 0].groupby(SEG + ["chart", "mod"]).loss.agg(["min", "size"]).reset_index()
    best = groups[groups["size"] >= 2]
    summarize(ref, best, "All bests before any ACC selection, reference remains A995")
    loss = best["min"].astype("float64")
    summarize(ref, best[(loss < np.log1p(-0.9)) & (loss >= np.log1p(-0.995))], "A995")


if __name__ == "__main__":
    main()
