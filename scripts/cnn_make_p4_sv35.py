"""Build or check the three SV35 subsets of the frozen CNN P4 assignment."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_p4 as p4, cnn_history_data as data  # noqa: E402
from dcr.cnn_history_train import plan_digest  # noqa: E402
from scripts import cnn_history_make_p4 as parent  # noqa: E402
from scripts.cnn_input_export_od import read_od  # noqa: E402
from scripts.cnn_sv_filter_features import measure  # noqa: E402


def inspect_chart(job):
    bid, checksum = job
    path = data.OSU_DIR / f"{bid}.osu"
    od = read_od(path, checksum)  # also verifies the file MD5
    events, frames = data.charts.parse_chart.__wrapped__(str(path))
    attrs = data.attributes.parse_attributes.__wrapped__(str(path))
    if len(events) != attrs.n_notes or tuple(data._SPEC.names[17:19]) != (
        "sv",
        "sv_change",
    ):
        raise ValueError(f"Unexpected chart geometry or channels for {bid}")
    times = np.floor(attrs.t_ms / 10).astype(np.int64)
    onsets = np.bincount(times, minlength=frames)
    features = data.attributes.build_attribute_window(attrs, 0, frames, spec=data._SPEC)
    stats = measure(features[9], features[10], onsets)
    hits = round(stats["exposure_1s"] * stats["notes"])
    return stats["notes"], hits, od


def scan(source, workers):
    table = (
        source[["beatmap_id", "split"]]
        .drop_duplicates()
        .set_index("beatmap_id", verify_integrity=True)
        .sort_index()
    )
    table.index = table.index.astype("int64")
    meta = pd.read_csv(
        parent.METADATA, usecols=["beatmap_id", "beatmapset_id", "checksum"]
    )
    meta = meta.set_index("beatmap_id", verify_integrity=True).loc[table.index]
    pinned = pd.read_csv(parent.CHARTS).set_index("beatmap_id", verify_integrity=True)
    if (
        not meta.checksum.equals(pinned.loc[table.index].checksum)
        or not (meta.beatmapset_id > 0).all()
    ):
        raise ValueError("Unknown chart or family revision")
    table = table.join(meta[["beatmapset_id", "checksum"]])
    with Pool(workers) as pool:
        stats = []
        for item in pool.imap(inspect_chart, table.checksum.items(), chunksize=20):
            stats.append(item)
            if len(stats) % 2000 == 0:
                print(f"Checked {len(stats)}/{len(table)} .osu files", flush=True)
    table["notes"], table["exposed"], table["od"] = zip(*stats)
    table["excluded"] = 100 * table.exposed >= 35 * table.notes
    return table


def schedule(train, seed):
    plan = data.sample_plan(train, seed)
    seen = np.cumsum([0] + [len(x[3]) for x in plan])
    warm = int(np.searchsorted(seen, 100000))
    return dict(
        sha256=plan_digest(plan),
        warm=[warm, int(seen[warm])],
        end=[len(plan), int(seen[-1])],
    )


def build(check, workers, rescan):
    data.load_records()  # validate logical parent hash, counts and chart revision
    source = pd.read_parquet(parent.OUTPUT)
    if parent.sha(parent.METADATA) != parent.HASHES[parent.METADATA]:
        raise ValueError("Unexpected beatmap metadata")
    if check and not p4.CHARTS.exists():
        raise FileNotFoundError(p4.CHARTS)
    if rescan or not p4.CHARTS.exists():
        table = scan(source, workers)
        if p4.CHARTS.exists():
            pd.testing.assert_frame_equal(
                table, pd.read_csv(p4.CHARTS, index_col=0), check_exact=True
            )
        else:
            payload = gzip.compress(table.to_csv().encode(), mtime=0)
    if p4.CHARTS.exists():
        payload = p4.CHARTS.read_bytes()
        table = pd.read_csv(p4.CHARTS, index_col=0)
    assignments = (
        source[["beatmap_id", "split"]]
        .drop_duplicates()
        .set_index("beatmap_id", verify_integrity=True)
        .sort_index()
    )
    assignments.index = assignments.index.astype("int64")
    pd.testing.assert_series_equal(table.split, assignments.split)
    if (
        not table.notes.gt(0).all()
        or not table.exposed.between(0, table.notes).all()
        or not table.excluded.equals(100 * table.exposed >= 35 * table.notes)
    ):
        raise ValueError("Invalid exposure counts or SV35 decisions")
    rows = source[~source.beatmap_id.isin(table.index[table.excluded])].reset_index(
        drop=True
    )
    if (
        p4.rows_hash(rows)
        != "1e0aaeb779e46db57f3cc8f4546e2eeb1e4c0680f069f115e6d61c6078575534"
    ):
        raise ValueError("Unexpected SV35 cohort")
    retained = table.loc[~table.excluded]
    report = parent.check(
        rows, source.loc[source.beatmap_id.isin(retained.index)], table.beatmapset_id
    )
    report.pop("exact_test_rows")  # only surviving test rows match the parent
    report.update(
        protocol=p4.PROTOCOL,
        parent=json.loads(parent.REPORT.read_text())["protocol"],
        parent_rows_sha256=p4.rows_hash(source),
        parent_manifest_sha256=parent.sha(parent.REPORT),
        rows_sha256=p4.rows_hash(rows),
        chart_table_sha256=hashlib.sha256(payload).hexdigest(),
        exclude="100 * exposed >= 35 * notes",
        exposed="100 Hz onset t with abs(diff(encoded_sv)) > 0.1 at any frame in [t-99,t]",
        dan="exactly one loss <= log1p(-0.965), full post-SV35 segment weights",
    )
    outputs = {p4.SPLIT: rows}
    for part in p4.PARTS:
        block = rows.loc[rows.split == part].reset_index(drop=True)
        outputs[p4.FILES[part]] = block
        n = block.groupby("player_id").size()
        passed = (
            (block.loss.astype(np.float64) <= np.log1p(-0.965))
            .groupby(block.player_id)
            .sum()
        )
        report["coverage"][part].update(
            rows_sha256=p4.rows_hash(block),
            removed_charts=int((table.excluded & table.split.eq(part)).sum()),
            removed_records=int(source.split.eq(part).sum()) - len(block),
            dan_pairs=int((passed * (n - passed)).sum()),
        )
    report["plans"] = {
        str(s): schedule(outputs[p4.FILES["train"]], s) for s in range(3)
    }
    text = json.dumps(report, sort_keys=True, indent=2) + "\n"
    if check or p4.SPLIT_INFO.exists():
        if p4.SPLIT_INFO.read_text() != text:
            raise ValueError("Generated protocol differs from the locked SV35 manifest")
    for path, frame in outputs.items():
        if check or path.exists():
            pd.testing.assert_frame_equal(
                frame, pd.read_parquet(path), check_exact=True
            )
    if not check:
        for path, frame in outputs.items():
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                    staged = Path(tmp) / path.name
                    frame.to_parquet(staged, index=False, compression="zstd")
                    pd.testing.assert_frame_equal(
                        frame, pd.read_parquet(staged), check_exact=True
                    )
                    staged.chmod(0o600)
                    staged.replace(path)
        if not p4.CHARTS.exists():
            p4.CHARTS.write_bytes(payload)
        if not p4.SPLIT_INFO.exists():
            p4.SPLIT_INFO.write_text(text)
    print(p4.SPLIT, report["rows_sha256"])
    print(pd.DataFrame(report["coverage"]).drop(index="rows_sha256").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Verify without writing")
    parser.add_argument(
        "--rescan",
        action="store_true",
        help="Recompute every decision from pinned .osu files",
    )
    args = parser.parse_args()
    build(args.check, args.workers, args.rescan)
