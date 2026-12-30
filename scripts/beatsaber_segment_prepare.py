"""Turn verified train-only note scores into anonymous 20-second segment comparisons."""

import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_segment_plan import BASE, PILOT, PLAN, RUN, b, chart, digest

PARENT = BASE / "njs192_900k"
DATA = BASE / "segment20_900k"
PAIRS = 900000
SEED = 0


def prepare():
    os.umask(0o077)
    db = sqlite3.connect((RUN / "notes.sqlite3").as_uri() + "?mode=ro", uri=True)
    if db.execute("select sha from source").fetchone() != (digest(PLAN),):
        raise ValueError("Unknown score queue")
    with np.load(PLAN) as z:
        train_rows = z["row"]
    parent_sha = digest(PARENT / "manifest.json")
    if parent_sha != "8a2a84d69f2eef351ca8357bc7397eea0dda0572eba1e17f02e080c5c328c677":
        raise ValueError("Unexpected reference")
    meta = json.loads((PARENT / "manifest.json").read_text())
    assert digest(PILOT / "train.npz") == meta["train_sha256"]
    train = b.load_pairs(PILOT, "train")
    data = DATA
    data.mkdir(parents=True, exist_ok=False)
    for key in ("phase_events.npz", "charts.npz", "njs.npy"):
        assert digest(PARENT / key) == meta["files"][key]
        os.link(PARENT / key, data / key)
    with np.load(data / "phase_events.npz") as z:
        ptr, ts = z["note_ptr"], z["note_times"]
    board = []
    starts = []
    members = []
    samples = []
    windows = {}
    for seq, row, k, period, blob, w in db.execute(
        "select seq,train_row,board,period,scores,windows from results where status='ok' order by board,train_row"
    ):
        assert (
            train_rows[seq] == row
            and train.index[row] == k
            and train.offsets[period] <= row < train.offsets[period + 1]
        )
        if k not in windows:
            notes, masked = chart(train.boards[k])
            t = notes[:, 0]
            np.testing.assert_array_equal(t, ts[ptr[k] : ptr[k + 1]])
            bins = (t // 20).astype(int)
            indices = np.flatnonzero(~masked)
            n = np.bincount(bins[indices], minlength=bins.max() + 1)
            valid = np.flatnonzero(n[:-1] >= 20)
            ids = np.arange(len(board), len(board) + len(valid))
            for v in valid:
                board.append(k)
                starts.append(int(v) * 20)
                members.append(np.flatnonzero((bins == v) & ~masked).astype("i4"))
            windows[k] = len(ids)
        scores = np.frombuffer(blob, dtype=np.uint8)
        assert (
            len(ids) == w
            and np.array_equal(scores == 255, masked)
            and np.all(scores[indices] <= 115)
        )
        totals = np.bincount(
            bins[indices], weights=scores[indices], minlength=len(n)
        ).astype(np.int64)
        samples.extend(
            (period, row, s, int(totals[v]), n[v]) for s, v in zip(ids, valid)
        )
    assert len(samples) == 170528 and len(board) == 21211
    periods, plays, segments, points, count = np.array(
        sorted(samples), dtype=np.int64
    ).T
    _, sizes = np.unique(periods, return_counts=True)
    keep = np.repeat(sizes > 1, sizes)
    offsets = np.r_[0, np.cumsum(sizes[sizes > 1])]
    segments, points, count, periods, plays = (
        x[keep] for x in (segments, points, count, periods, plays)
    )
    # Record-balanced sampling as in Pairs.sample. Cross multiply integer fractions for exact ties.
    rng = np.random.default_rng(SEED)
    a = rng.integers(len(segments), size=PAIRS)
    group = np.searchsorted(offsets, a, side="right") - 1
    c = rng.integers(offsets[group], offsets[group + 1] - 1)
    c += c >= a
    i, j = segments[a].astype("i4"), segments[c].astype("i4")
    y = ((1 + np.sign(points[a] * count[c] - points[c] * count[a])) / 2).astype("f4")
    parents = np.array(board, dtype="i4")
    assert (
        np.all(periods[a] == periods[c])
        and (i != j).all()
        and np.array_equal(parents[i] == parents[j], plays[a] == plays[c])
    )
    np.savez_compressed(
        data / "segments.npz",
        parent=parents,
        start=np.array(starts, dtype="i4"),
        ptr=np.r_[0, np.cumsum(list(map(len, members)))],
        member=np.concatenate(members),
    )
    np.savez_compressed(
        data / "draws_0.npz", i=i, j=j, y=y, seed=SEED, n_train=len(board)
    )
    for key in ("segments.npz", "draws_0.npz"):
        meta["files"][key] = digest(data / key)
    meta.pop("prefix_pairs")
    meta.update(
        baseline_manifest_sha256=parent_sha,
        n_segments=len(board),
        seconds=20,
        eligible_records=len(segments),
        plays=len(np.unique(plays)),
        charts=len(windows),
        same_chart=int(np.sum(parents[i] == parents[j])),
        ties=int(np.sum(y == 0.5)),
        unique_sampled=int(
            len(np.unique(np.minimum(a, c) * len(segments) + np.maximum(a, c)))
        ),
    )
    (data / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, digest(data / "manifest.json"))


if __name__ == "__main__":
    prepare()
