"""Offline personal mania probe. Read an indexed ZIP in memory, never extract it.

The local series is a proxy from matched key presses. It does not recreate the
game's judgements. All comparisons of timing error are within one play.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import struct
import sys
import zipfile

from numba import njit
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_sv35_raster as raster

OUT = p4.RUN_DIR / "personal"


def read_string(f):
    flag = f.read(1)
    if flag == b"\0":
        return ""
    if flag != b"\x0b":
        raise ValueError("Bad string marker")
    n = 0
    for shift in range(0, 35, 7):
        byte = f.read(1)[0]
        n |= (byte & 127) << shift
        if byte < 128:
            return f.read(n).decode("utf-8")
    raise ValueError("Unexpected string size")


def replay(blob):
    f = io.BytesIO(blob)
    mode, version = struct.unpack("<BI", f.read(5))
    checksum, name = read_string(f), read_string(f)
    read_string(f)
    counts = struct.unpack("<6H", f.read(12))
    _, _, _, mods = struct.unpack("<IHBI", f.read(11))
    read_string(f)
    _, size = struct.unpack("<qi", f.read(12))
    if mode != 3 or size <= 0 or f.tell() + size > len(blob):
        raise ValueError("Expected a mania replay with an action stream")
    return checksum.lower(), name, version, mods, counts, f.read(size)


def inventory(archive):
    with zipfile.ZipFile(archive) as z:
        csv, = (n for n in z.namelist() if n.endswith(".csv"))
        data = pd.read_csv(io.BytesIO(z.read(csv)))
        records = {}
        for path in z.namelist():
            if path.endswith(".osr"):
                blob = z.read(path)
                records[hashlib.sha256(blob).hexdigest()] = replay(blob)
    if not data.replay_sha256.is_unique or set(data.replay_sha256) != set(records):
        raise ValueError("Replay digests and index disagree")
    players = data.osr_player.value_counts()
    if len(players) > 1 and players.iloc[0] == players.iloc[1]:
        raise ValueError("No unique primary account")
    for row in data.itertuples():
        _, name, version, *_ = records[row.replay_sha256]
        if row.osr_player != name or row.osr_version != version:
            raise ValueError("OSR and index disagree")
    main = data.loc[data.osr_player == players.index[0]].copy()
    main["checksum"] = [records[d][0] for d in main.replay_sha256]
    clean = main.loc[(main.mods_json.isna() | (main.mods_json == '[]'))
                     & main["rank"].ne("F") & ~main.is_legacy_score]
    selected = clean.merge(p4.chart_table().reset_index(), on="checksum", validate="m:1")
    stats = dict(archive=len(data), accounts=len(players), all_charts=data.beatmap_hash.nunique(),
                 primary=len(main), primary_charts=main.checksum.nunique(), filtered=len(clean),
                 sv35=len(selected), charts=selected.beatmap_id.nunique())
    print("Selection", stats, flush=True)
    return selected, records, stats


def presses(compressed):
    # mania stores the held key mask in X. Retain the negative starting time.
    payload = lzma.decompress(compressed).rstrip(b",")
    frames = np.fromstring(payload.replace(b"|", b","), sep=",").reshape(-1, 4)
    frames = frames[frames[:, 0] != -12345]
    times = np.rint(frames[:, 0]).astype(np.int64).cumsum()
    masks = frames[:, 1].astype(np.int32)
    if (np.any(np.diff(times) < 0) or np.any((masks < 0) | (masks > 15))
            or not np.array_equal(masks, frames[:, 1])):
        raise ValueError("Expected ordered native 4K lazer frames")
    down = masks & ~np.r_[0, masks[:-1]]
    return [times[(down & (1 << lane)) != 0] for lane in range(4)]


@njit
def pair_keys(notes, hits, gate):
    """Minimum-cost order-preserving alignment. Each skip costs gate/2 ms."""
    n, m = len(notes), len(hits)
    moves = np.zeros((n + 1, m + 1), np.uint8)
    prev = np.arange(m + 1, dtype=np.int64) * gate
    curr = np.empty_like(prev)
    for i in range(1, n + 1):
        curr[0] = gate * i
        for j in range(1, m + 1):
            gap = abs(hits[j - 1] - notes[i - 1])
            skip = min(prev[j], curr[j - 1]) + gate
            if gap < gate and prev[j - 1] + 2 * gap < skip:
                curr[j] = prev[j - 1] + 2 * gap
                moves[i, j] = 2
            else:
                curr[j] = skip
                moves[i, j] = int(prev[j] > curr[j - 1])
        prev, curr = curr, prev
    errors = np.full(n, np.nan)
    i, j = n, m
    while i and j:
        move = moves[i, j]
        if move == 2:
            errors[i - 1] = hits[j - 1] - notes[i - 1]
            i -= 1
            j -= 1
        elif move == 1:
            j -= 1
        else:
            i -= 1
    return errors


def prepare(archive, gate, ids_only=False):
    plays, records, stats = inventory(archive)
    ids = sorted(plays.beatmap_id.unique())
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    (OUT / "ids.txt").write_text("".join(f"{i}\n" for i in ids))
    if ids_only:
        return
    errors, dropped = {}, 0
    for key, group in plays.groupby("beatmap_id"):
        row = group.iloc[0]
        path = p4.history.OSU_DIR / f"{key}.osu"
        events = raster._events(path, row.checksum, row.notes)
        if (group.beatmap_hash != hashlib.sha256(path.read_bytes()).hexdigest()).any():
            raise ValueError("Chart SHA-256 mismatch")
        indices = [np.flatnonzero(events[:, 1] == lane) for lane in range(4)]
        rows = []
        for sha in group.replay_sha256:
            _, _, _, mods, counts, frames = records[sha]
            if mods != 0:
                raise ValueError("Unexpected mod flags in no-mod subset")
            if sum(counts) != len(events) + np.count_nonzero(events[:, 2] >= 0):
                dropped += 1
                continue
            hits = presses(frames)
            err = np.full(len(events), np.nan)
            for idx, lane_hits in zip(indices, hits):
                err[idx] = pair_keys(events[idx, 0], lane_hits, gate)
            rows.append(err.astype(np.float32))
        if rows:
            errors[str(key)] = np.stack(rows)
        if len(errors) % 50 == 0:
            print("Aligned", len(errors), flush=True)
    stats.update(count_mismatch=dropped, aligned=sum(len(a) for a in errors.values()),
                 onsets=sum(a.size for a in errors.values()),
                 matched=sum(int(np.isfinite(a).sum()) for a in errors.values()))
    print(stats, flush=True)
    np.savez_compressed(OUT / f"timing_{gate}.npz", **errors)
    (OUT / f"selection_{gate}.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--gate", type=int, default=110)
    parser.add_argument("--ids-only", action="store_true")
    args = parser.parse_args()
    if args.gate <= 0:
        parser.error("Expected positive gate in milliseconds")
    prepare(args.zip, args.gate, args.ids_only)
