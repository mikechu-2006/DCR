"""Recover best scores above 99.5% on the exact account/chart assignment of capped SV35."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as p4  # noqa: E402
from scripts.cnn_make_p4_sv35 import schedule  # noqa: E402

RAW = p4.ROOT / "data/processed/step0_full.parquet"
SEGMENT = ["player_id_base", "player_seg"]
KEY = [*SEGMENT, "beatmap_id"]
WINDOW = pd.Timedelta(days=180)
CAP = np.log1p(-.995)
FLOOR = np.log1p(-.90)


def segment_ids(times):
    """Reconstruct the original fixed-window IDs before chart, pair or ACC selection."""
    summary = times.groupby("player_id").timestamp.agg(["size", "min"])
    first = summary["min"][summary["size"] >= 20]
    times = times[times.player_id.isin(first.index)]
    seg = ((times.timestamp - times.player_id.map(first)) // WINDOW).astype("int32")
    keys = pd.DataFrame({"player_id_base": times.player_id, "player_seg": seg})
    keys = keys.drop_duplicates().sort_values(SEGMENT)
    keys["player_id"] = keys.player_id_base.astype("int64")
    later = keys.player_seg.ne(0)
    keys.loc[later, "player_id"] = int(first.index.max()) + 1 + np.arange(later.sum())
    return first, keys


def replay(old, raw=RAW):
    # Every account's window and global segment ID depend on the full timestamp
    # history. Only retain scoring rows for an observed account/chart split match.
    first, ids = segment_ids(pd.read_parquet(raw, columns=["player_id", "timestamp"]))
    print("Rebuilt original 180-day window identifiers", flush=True)
    account = old.drop_duplicates("player_id_base").set_index("player_id_base").split
    chart = old.drop_duplicates("beatmap_id").set_index("beatmap_id").split
    if not account.index.isin(first.index).all():
        raise ValueError("Original account below the play floor")
    keep = []
    fields = ["player_id", "beatmap_id", "timestamp", "playcount_cur", "loss"]
    for batch in pq.ParquetFile(raw).iter_batches(batch_size=500_000, columns=fields):
        table = batch.to_pandas()
        split = table.player_id.map(account)
        matches = split.notna() & split.eq(table.beatmap_id.map(chart))
        keep.append(table.loc[matches].assign(split=split[matches]))
    plays = pd.concat(keep, ignore_index=True).rename(columns={"player_id": "player_id_base"})
    del keep
    plays["player_seg"] = ((plays.timestamp - plays.player_id_base.map(first)) // WINDOW).astype("int32")
    plays["n_plays"] = plays.groupby(KEY, sort=False).loss.transform("size")
    plays = plays[plays.n_plays >= 2]
    best = plays.sort_values(["loss", "timestamp", "playcount_cur"]).drop_duplicates(KEY).sort_index()
    best = best[best.loss.astype(float) < FLOOR]
    rows = best.merge(ids, on=SEGMENT, validate="many_to_one", how="left", sort=False)
    rows = rows[old.columns].astype(old.dtypes)
    # Match every original field and preserve its exact row order for nested analyses.
    recover = rows.loss.astype(float) >= CAP
    before = old.set_index(KEY, verify_integrity=True)
    original = rows[recover].set_index(KEY, verify_integrity=True)
    if len(original) != len(before):
        raise ValueError("Reapplying the ACC ceiling did not recover the old cohort")
    pd.testing.assert_frame_equal(before, original.loc[before.index], check_exact=True)
    added = rows[~recover]
    return pd.concat([old, added], ignore_index=True)


def summarize(old, rows, charts):
    if rows.isna().any(axis=None) or not np.isfinite(rows.loss).all():
        raise ValueError("Missing or invalid records")
    if (rows.duplicated(KEY).any() or rows.duplicated(["player_id", "beatmap_id"]).any()
            or not rows.n_plays.ge(2).all() or not rows.loss.astype(float).lt(FLOOR).all()):
        raise ValueError("Duplicate or ineligible scores")
    ids = rows[[*SEGMENT, "player_id"]].drop_duplicates()
    if ids.duplicated(SEGMENT).any() or ids.player_id.duplicated().any():
        raise ValueError("Ambiguous account-window IDs")
    if not rows.beatmap_id.map(charts.split).equals(rows.split):
        raise ValueError("Unexpected chart assignment")
    pd.testing.assert_frame_equal(old, rows[rows.loss.astype(float) >= CAP].reset_index(drop=True), check_exact=True)
    frames, coverage, overlaps = {}, {}, {}
    for part in p4.PARTS:
        source = old.loc[old.split == part]
        block = frames[part] = rows.loc[rows.split == part].reset_index(drop=True)
        for col in ("player_id_base", "beatmap_id"):
            if set(source[col]) != set(block[col]):
                raise ValueError(f"Changed {part} {col} assignment")
        n = block.groupby("player_id").size()
        use = block[block.player_id.isin(n[n >= 2].index)]
        passed = (block.loss.astype(float) <= np.log1p(-.965)).groupby(block.player_id).sum()
        counts = dict(records=len(block), accounts=block.player_id_base.nunique(),
                      charts=block.beatmap_id.nunique(), families=block.beatmap_id.map(charts.beatmapset_id).nunique(),
                      segments=len(n), comparable_accounts=use.player_id_base.nunique(),
                      comparable_charts=use.beatmap_id.nunique(), comparable_segments=int((n >= 2).sum()),
                      comparable_records=len(use), pairs=int((n*(n-1)//2).sum()), dan_pairs=int((passed*(n-passed)).sum()),
                      restored_records=len(block)-len(source), restored_segments=len(n)-source.player_id.nunique(),
                      rows_sha256=p4.rows_hash(block))
        coverage[part] = counts
        print(part, counts, flush=True)
    for a, b in combinations(p4.PARTS, 2):
        overlap = {k: len(set(frames[a][k]) & set(frames[b][k])) for k in ("player_id_base", "player_id", "beatmap_id")}
        families = [set(frames[k].beatmap_id.map(charts.beatmapset_id)) for k in (a, b)]
        overlap["beatmapset_id"] = len(families[0] & families[1])
        if any(overlap.values()):
            raise ValueError("Overlapping no-ceiling partitions")
        overlaps[f"{a}_{b}"] = overlap
    return frames, coverage, overlaps


def build(check=False):
    old = p4.capped.load_records()
    charts = p4.chart_table()
    rows = replay(old)
    frames, coverage, overlap = summarize(old, rows, charts)
    base = p4.capped.manifest()
    info = dict(protocol=p4.PROTOCOL, parent=p4.capped.PROTOCOL,
                parent_rows_sha256=base["rows_sha256"], parent_manifest_sha256=p4.history._sha256(p4.capped.SPLIT_INFO),
                chart_table_sha256=base["chart_table_sha256"], step0_sha256=p4.history._sha256(RAW),
                rows_sha256=p4.rows_hash(rows), coverage=coverage, overlap=overlap,
                exclude=base["exclude"], exposed=base["exposed"], dan=base["dan"],
                assignment="Same per-split accounts and charts as the capped SV35 table",
                window_days=180, min_plays_per_player=20, min_plays_per_pair=2, acc_floor_exclusive=.90,
                max_best_acc=None, row_order="Capped records in original order followed by restored records in step0 order",
                plans={str(s): schedule(frames["train"], s) for s in range(3)})
    text = json.dumps(info, sort_keys=True, indent=2, allow_nan=False) + "\n"
    outputs = {p4.SPLIT: rows, **{p4.FILES[k]: v for k, v in frames.items()}}
    if (check or p4.SPLIT_INFO.exists()) and p4.SPLIT_INFO.read_text() != text:
        raise ValueError("Generated protocol differs from the no-ceiling manifest")
    for path, frame in outputs.items():
        if check or path.exists():
            pd.testing.assert_frame_equal(frame, pd.read_parquet(path), check_exact=True)
    if not check:
        for path, frame in outputs.items():
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                staged = Path(tmp) / path.name
                frame.to_parquet(staged, index=False, compression="zstd")
                pd.testing.assert_frame_equal(frame, pd.read_parquet(staged), check_exact=True)
                staged.chmod(0o600)
                staged.replace(path)
        if not p4.SPLIT_INFO.exists():
            p4.SPLIT_INFO.write_text(text)
    print(p4.SPLIT, info["rows_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify all tables and the manifest without writing")
    build(parser.parse_args().check)
