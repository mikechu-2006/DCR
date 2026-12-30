"""Extract continuous-time chart events, in the frozen training order, for Beat Saber phase augmentation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import beatsaber_charts as bs
from scripts.beatsaber_fetch import ROOT, catalog, entries, filename
from scripts.beatsaber_njs_prepare import PINNED, PILOT, digest

OUT = PILOT.parent / "njs192_900k" / "phase_events.npz"


def wall_events(walls, clock):
    """Use continuous intervals, including sub-frame walls invisible at phase zero."""
    result = []
    if walls:
        start, duration = np.array(walls, dtype=float).T[:2]
        seconds = clock([start, start + duration]).T
        for (_, _, x, y, w, h), (a, b) in zip(walls, seconds):
            x, y, w, h = map(bs._int, (x, y, w, h))
            for row in range(max(0, y), min(3, y + h)):
                for col in range(max(0, x), min(4, x + w)):
                    result.append((a, b, 108 + 4 * row + col))
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def extract(info, chart, difficulty, audio=None):
    """Capture inputs to the published decoder's rasterization without changing its globals."""
    raw = {}

    def capture_pack(times, channels, values, wall_keys):
        raw.update(times=times, channels=channels.astype(np.uint8), values=values)
        return bs._pack(times, channels, values, wall_keys)

    def capture_walls(walls, clock):
        raw["walls"] = wall_events(walls, clock)
        return bs._walls(walls, clock)

    parser = bs.parse_chart
    scope = dict(parser.__globals__, _pack=capture_pack, _walls=capture_walls)
    parsed = FunctionType(parser.__code__, scope)(info, chart, difficulty, audio)
    raw["note_times"] = parsed["notes"][:, 0].copy()
    return raw


def raster(raw, ms=0):
    """Reference reconstruction with the unchanged half-open visible wall rule."""
    shift = ms / 1000.0
    walls = [
        (a, 0.0, int(c - 108) % 4, int(c - 108) // 4, 1, 1) for a, b, c in raw["walls"]
    ]

    def edges(_):
        return raw["walls"][:, :2].T + shift

    wall_keys = list(bs._walls(walls, edges))
    frame, channel, value = bs._pack(
        raw["times"] + shift, raw["channels"].astype(np.int64), raw["values"], wall_keys
    )
    events = (
        np.floor((raw["note_times"] + shift) * 100 + 0.5 + 1e-9).astype(np.int32) // 2
    )
    return dict(
        frame=frame,
        channel=channel,
        value=value,
        events=events,
        length=(int(frame[-1]) // 2 + 1) * 2,
    )


def load_one(spec):
    h, diff = spec
    path = ROOT / h
    info = json.loads((path / "info.dat").read_bytes())
    audio = None
    if "difficultyBeatmaps" in info:
        audio = json.loads(
            (path / filename(info["audio"]["audioDataFilename"])).read_bytes()
        )
    name = next(k for m, d, k in entries(info) if m == "Standard" and d == diff)
    chart = json.loads((path / name).read_bytes())
    raw = extract(info, chart, diff, audio)
    return raw, raster(raw)


def build(dump, out, workers):
    if out.exists():
        raise FileExistsError(out)
    src = PILOT.parent / "njs300k/charts.npz"
    if (
        digest(PILOT / "train.npz") != PINNED["train.npz"]
        or digest(src) != PINNED["worker/charts.npz"]
    ):
        raise ValueError("Unexpected training order or packed inputs")
    with np.load(PILOT / "train.npz") as z:
        ids, h = z["boards"], z["families"]
    if len(ids) != 2470:
        raise ValueError("Expected 2470 training charts")
    maps = catalog(dump)
    specs = [(str(group), maps[group][board]) for group, board in zip(h, ids)]
    with np.load(src) as z:
        ref = dict(z)
    cols = {k: [] for k in ["times", "channels", "values", "walls", "note_times"]}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (raw, packed) in enumerate(pool.map(load_one, specs, chunksize=5)):
            if packed["length"] != ref["length"][i]:
                raise ValueError(f"Incorrect chart length at index {i}")
            for k in ["frame", "channel", "value", "events"]:
                ptr = ref["events_ptr" if k == "events" else "frame_ptr"]
                if not np.array_equal(packed[k], ref[k][ptr[i] : ptr[i + 1]]):
                    raise ValueError(f"Incorrect {k} at index {i}")
            for key in cols:
                cols[key].append(raw[key])
            if (i + 1) % 250 == 0:
                print(i + 1, "verified", flush=True)
    del ref
    arrays = {
        p: np.r_[0, np.cumsum(list(map(len, cols[k])), dtype=np.int64)]
        for p, k in [
            ("ptr", "times"),
            ("wall_ptr", "walls"),
            ("note_ptr", "note_times"),
        ]
    }
    arrays.update({k: np.concatenate(col) for k, col in cols.items()})
    del cols
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / "events.npz"
        np.savez_compressed(target, **arrays)
        target.rename(out)
    print(
        "Verified",
        len(ids),
        "charts",
        {k: a.shape for k, a in arrays.items()},
        out.stat().st_size,
        digest(out),
        flush=True,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=3)
    build(**vars(p.parse_args()))
