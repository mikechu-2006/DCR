"""CNN data defaults to the P4 development split and the original outer test.

Run python scripts/cnn_history_make_p4.py, then python -m dcr.cnn_history_data.
Each shard contains independently accessible charts in either raw or losslessly
compressed format. Re-running the command checks source revisions and reuses
completed shards. Only the final index makes the dataset visible to trainers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from data2vec_main.d2v_main import attributes, charts


ROOT = Path(__file__).resolve().parents[1]
LEGACY_SPLIT = ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet"
SPLIT = ROOT / "data/processed/cnn_p4_fixed180_a995_s1.parquet"
SPLIT_INFO = ROOT / "manifests/cnn_p4_fixed180_a995_s1.json"
RUN_DIR = ROOT / "runs/cnn_p4"
CACHE_DIR = RUN_DIR / "cache"
SCHEDULES = (((1774, 100029), (5328, 300045)), ((1779, 100012), (5325, 300029)),
             ((1768, 100011), (5325, 300052)))
PLAN_DIGESTS = ("3f0e30014c99444cdc0d32908b685b826562fca54245dbaf0dd3aaee7c73fc05",
                "be35073bfac7e16aa7646c2cab659ca5e53c79ed0bd3778e5a765a94af2533fc",
                "4e68e3cb6ac4512f7f8f090058296e917ac99ebcb9931533ea60a51598c69b99")
LEGACY_SCHEDULES = (((1757, 100015), (5279, 300016)), ((1765, 100036), (5283, 300048)),
                    ((1763, 100040), (5280, 300041)))
MANIFEST = ROOT / "manifests/report_charts.csv.gz"
OSU_DIR = ROOT / "data/osu_cache"
_LEGACY_ROWS = {"train": 406798, "val": 39367, "test": 102782}
_LEGACY_COVERAGE = {
    "train": (12964, 406694, 25048, 9147289),
    "val": (1450, 39351, 7576, 96098),
    "test": (1357, 102782, 11043, 838959),
}
_COVERAGE = {
    "train": (10993, 264933, 17838, 5186509),
    "val": (2113, 23116, 3319, 125782),
    "test": (1357, 102782, 11043, 838959),
}
_SPEC = attributes.ChannelSpec.from_config({"data": {"channels": {"groups": {
    "release": {}, "tempo": {}, "sv": {}, "kiai": {},
}}}})
_VERSION = 1
_SHARD_SIZE = 64


def load_records(split=SPLIT, manifest=MANIFEST):
    """Read the locked CNN P4 cohort, preserving row order for all comparisons."""
    split = Path(split)
    legacy = split.name == LEGACY_SPLIT.name
    coverage = _LEGACY_COVERAGE if legacy else _COVERAGE
    if not split.exists() and not legacy:
        raise FileNotFoundError(f"Missing {split}. Run python scripts/cnn_history_make_p4.py")
    ids = pd.read_csv(manifest, usecols=["beatmap_id"]).beatmap_id
    if not ids.is_unique or ids.isna().any():
        raise ValueError(f"Invalid manifest IDs: {ids[ids.duplicated()].tolist()[:10]}")
    rows = pd.read_parquet(split)
    if not legacy:
        info = json.loads(SPLIT_INFO.read_text())
        checksum = hashlib.sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy("<u8").tobytes())
        if (checksum.hexdigest() != info["rows_sha256"]
                or _sha256(Path(manifest)) != info["sources"]["manifests/report_charts.csv.gz"]):
            raise ValueError("CNN P4 records or chart manifest do not match the locked split")
    rows = rows[["split", "player_id", "player_id_base", "beatmap_id", "loss"]]
    counts = rows.split.value_counts().to_dict()
    if counts != (_LEGACY_ROWS if legacy else {k: v[1] for k, v in coverage.items()}):
        raise ValueError(f"Unexpected raw fixed180 split: {counts}")
    rows = rows[rows.beatmap_id.isin(ids)].copy()
    rows["loss"] = rows.loss.astype(np.float64)
    bad = (rows.duplicated(["player_id", "beatmap_id"], keep=False)
           | rows.isna().any(axis=1) | ~np.isfinite(rows.loss))
    if bad.any():
        raise ValueError(f"Duplicate or invalid fixed180 records: {rows[bad].head()}")
    if rows.beatmap_id.nunique() != sum(v[0] for v in coverage.values()):
        raise ValueError("Unexpected chart count or overlapping splits")
    for name, expected in coverage.items():
        part = rows[rows.split == name]
        n = part.groupby("player_id").size()
        actual = (part.beatmap_id.nunique(), len(part), (n > 1).sum(), (n * (n - 1) // 2).sum())
        if actual != expected:
            raise ValueError(f"Unexpected {name} (charts, rows, segments, pairs): {actual}")
    return rows.reset_index(drop=True)


def sample_plan(records, seed, budget=300000):
    """One deterministic list of (unique charts, pair indices, labels, weights).

    Keep NumPy draws in the order used by the plan's budget simulator. A repeated
    segment contributes another independent draw, even within a single update.
    """
    train = records[records.split == "train"].sort_values(["player_id", "beatmap_id"])
    sizes = train.groupby("player_id").size().to_numpy()
    offsets = np.cumsum(sizes) - sizes
    offsets, sizes = offsets[sizes > 1], sizes[sizes > 1]
    if not len(sizes):
        raise ValueError("No comparable training segments")
    charts_all = train.beatmap_id.to_numpy(dtype=np.int64)
    losses = train.loss.to_numpy(dtype=np.float64)
    prob = sizes.astype(np.float64)
    prob /= prob.sum()
    pairs = {k: np.triu_indices(k, 1) for k in range(2, 7)}
    rng = np.random.default_rng(seed)
    plan, views = [], 0
    while views < budget:
        positions, segs, weights = {}, [], []
        for idx in rng.choice(len(sizes), size=4, replace=True, p=prob):
            k = min(6, int(sizes[idx]))
            rows = offsets[idx] + rng.choice(int(sizes[idx]), size=k, replace=False)
            ci = np.array([positions.setdefault(int(c), len(positions)) for c in charts_all[rows]])
            i, j = pairs[k]
            segs.append((ci[i], ci[j], rows[i], rows[j]))
            weights.extend([0.25 / len(i)] * len(i))
        ia, ib, a, b = (np.concatenate(v) for v in zip(*segs))
        y = np.where(losses[a] < losses[b], 1., np.where(losses[a] > losses[b], 0., 0.5))
        plan.append((list(positions), ia, ib, y.astype(np.float32), np.array(weights, np.float32)))
        views += len(y)
    return plan


def _rasterize(path):
    """A20 and p use the original nearest frame. Causal events use [t,t+10ms)."""
    # A single pass over the corpus should not retain hundreds of parsed charts
    # per worker. Bypass the training parser's LRU caches.
    events, f = charts.parse_chart.__wrapped__(str(path))
    attrs = attributes.parse_attributes.__wrapped__(str(path))
    if not events or f < 1 or len(events) != attrs.n_notes:
        raise ValueError(f"{path}: inconsistent object counts {len(events)}, {attrs.n_notes}")
    x = np.empty((20, f), dtype="<f4")
    x[:8] = charts.build_roll(events, f)
    x[8:] = attributes.build_attribute_window(attrs, 0, f, spec=_SPEC)
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: nonfinite A20 features")

    # Count each object once, including simultaneous onsets. A hold end has no
    # scoring mass. The history grid uses raw times independent of the Gaussians.
    token = np.fromiter((e.t // 2 for e in events), np.int64, count=len(events))
    p = np.bincount(token, minlength=(f + 1) // 2)
    t = np.floor(attrs.t_ms / 10).astype(np.int64)
    hold = attrs.kind == 1
    end = np.floor(attrs.end_ms[hold] / 10).astype(np.int64)
    if t.min() < 0 or t.max() >= f or (end < t[hold]).any() or (end >= f).any():
        raise ValueError(f"{path}: event outside the 100 Hz chart grid")
    h = np.zeros((4, 3, f), dtype=np.uint8)
    np.add.at(h[:, 0], (attrs.col, t), 1)
    np.add.at(h[:, 2], (attrs.col[hold], end), 1)
    for c, lo, hi in zip(attrs.col[hold], t[hold], end):
        h[c, 1, lo:hi] = 1
    if (p.max() > 255 or p.sum() != len(events)
            or h[:, 0].sum() != len(events) or h[:, 2].sum() != hold.sum()):
        raise ValueError(f"{path}: invalid onset or release counts")
    return x, h.reshape(12, f), p.astype(np.uint8)


def _save_json(path, payload):
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    tmp.replace(path)


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_shard(job):
    directory, osu_dir, codec, part, items = job
    for chart_id, expected in items:
        path = osu_dir / f"{chart_id}.osu"
        actual = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
        if actual != expected:
            raise ValueError(f"{path}: checksum {actual}, expected {expected}")
    key = hashlib.sha256(json.dumps([_VERSION, codec, items]).encode()).hexdigest()
    path = directory / f"part-{part:04d}-{key[:16]}.bin"
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        old = json.loads(meta.read_text())
        if old["key"] == key and old["sha256"] == _sha256(path):
            return old
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    entries = []
    digest = hashlib.sha256()
    with tmp.open("wb") as dest:
        for chart_id, _ in items:
            try:
                x, hist, p = _rasterize(osu_dir / f"{chart_id}.osu")
            except Exception as exc:
                raise ValueError(f"Chart {chart_id}: {exc}") from exc
            arrays = (x, hist, p)
            if codec == "lz4":
                arrays = (pa.compress(b"".join(arrays), codec="lz4"),)
            start = dest.tell()
            for arr in arrays:
                dest.write(arr)
                digest.update(arr)
            entries.append([chart_id, x.shape[1], int(p.sum()), start, dest.tell() - start])
    tmp.replace(path)
    result = dict(file=path.name, key=key, sha256=digest.hexdigest(), entries=entries)
    _save_json(meta, result)
    return result


def build_cache(cache_dir, workers, osu_dir=OSU_DIR, split=SPLIT, manifest=MANIFEST, codec="lz4"):
    if workers < 1 or codec not in ("raw", "lz4"):
        raise ValueError("workers must be positive and codec must be raw or lz4")
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    records = load_records(split, manifest)
    ids = sorted(map(int, records.beatmap_id.unique()))
    checks = pd.read_csv(manifest).set_index("beatmap_id").checksum
    items = [(i, str(checks.at[i])) for i in ids]
    jobs = [(directory, Path(osu_dir), codec, start // _SHARD_SIZE, items[start:start + _SHARD_SIZE])
            for start in range(0, len(items), _SHARD_SIZE)]
    print(f"Building {len(items)} charts, {len(jobs)} shards, {codec}, {workers} workers", flush=True)
    shards = []
    with Pool(workers) as pool:
        for n, result in enumerate(pool.imap_unordered(_build_shard, jobs), 1):
            shards.append(result)
            if n == 1 or n % 10 == 0 or n == len(jobs):
                print(f"Verified {n}/{len(jobs)} shards", flush=True)
    shards.sort(key=lambda s: s["file"])
    if [e[0] for s in shards for e in s["entries"]] != ids:
        raise ValueError("Cache coverage mismatch")
    index = dict(version=_VERSION, codec=codec, split_sha256=_sha256(Path(split)),
                 manifest_sha256=_sha256(Path(manifest)), shards=shards)
    _save_json(directory / "index.json", index)
    print(f"Ready: {directory / 'index.json'} sha256={_sha256(directory / 'index.json')}", flush=True)


class ChartCache:
    """Read-only shard mappings. Every batch owns its padded CPU tensors."""

    def __init__(self, cache_dir):
        self.directory = Path(cache_dir)
        self.index = json.loads((self.directory / "index.json").read_text())
        self.codec = self.index["codec"]
        if self.index["version"] != _VERSION or self.codec not in ("raw", "lz4"):
            raise ValueError("Unsupported CNN input cache, rebuild with dcr.cnn_history_data")
        self.frames, self.notes, self._entry, self._files = {}, {}, {}, {}
        for shard in self.index["shards"]:
            file = shard["file"]
            cursor = 0
            for chart_id, frames, notes, offset, size in shard["entries"]:
                if chart_id in self.frames or min(frames, notes, size) <= 0 or cursor != offset:
                    raise ValueError(f"Bad cache index for chart {chart_id}")
                self.frames[chart_id], self.notes[chart_id] = frames, notes
                self._entry[chart_id] = (file, offset, size)
                cursor += size
            if (self.directory / file).stat().st_size != cursor:
                raise ValueError(f"Truncated shard {file}, resume cache build")
        self.ids = list(self.frames)

    def batch(self, ids):
        import torch
        lengths = np.array([self.frames[i] for i in ids], dtype=np.int64)
        b, f = len(ids), (int(lengths.max()) + 19) // 20 * 20
        x = np.zeros((b, 20, f), np.float32)
        h = np.zeros((b, 12, f), np.float32)
        p = np.zeros((b, f // 2), np.float32)
        for j, i in enumerate(ids):
            n = self.frames[i]
            file, offset, size = self._entry[i]
            if file not in self._files:
                self._files[file] = np.memmap(self.directory / file, dtype=np.uint8, mode="r")
            data = self._files[file][offset:offset + size]
            count = (n + 1) // 2
            if self.codec == "lz4":
                data = pa.decompress(data, decompressed_size=92 * n + count, codec="lz4")
            x[j, :, :n] = np.frombuffer(data, "<f4", 20 * n).reshape(20, n)
            h[j, :, :n] = np.frombuffer(data, np.uint8, 12 * n, 80 * n).reshape(12, n)
            p[j, :count] = np.frombuffer(data, np.uint8, count, 92 * n)
        return tuple(map(torch.from_numpy, (x, h, p, lengths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--osu-dir", type=Path, default=OSU_DIR)
    parser.add_argument("--split", type=Path, default=SPLIT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--codec", choices=("raw", "lz4"), default="lz4")
    build_cache(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
