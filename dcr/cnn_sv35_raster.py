"""Millisecond event cache for P4/SV35 S and H models (12 active input channels).

Build a portable train/validation archive with
python -B -m dcr.cnn_sv35_raster --output events.npz
Only the chart manifest and archive are needed to use it. With no archive, raw
charts are parsed lazily and the reference cache supplies the frame counts.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

from dcr import cnn_p4 as p4
from dcr.cm3p_offline import parse_osu


def _events(path, checksum, count):
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f"{path}: incorrect chart revision")
    chart = parse_osu(path)
    if chart.mode != 3 or chart.circle_size != 4:
        raise ValueError(f"{path}: expected osu!mania 4K")
    events = np.asarray([
        (o.time_ms, max(0, min(3, o.x // 128)),
         max(o.time_ms + 1, o.end_ms) if o.kind == "hold" else -1)
        for o in chart.objects if o.kind in ("circle", "hold")
    ], dtype=np.int32)
    if events.shape != (count, 3) or events[0, 0] < 0:
        raise ValueError(f"{path}: unexpected notes")
    return events


def _nearest(ms):
    # Match Python round(t * 100 / 1000.0), including ties to even.
    return np.rint(ms / 10.0).astype(np.int32)


def _length(events, offset=0):
    starts, _, ends = events.T
    hold = ends >= 0
    last = _nearest(starts[-1] + offset)
    if hold.any():
        last = max(last, _nearest(ends.max() + offset),
                   _nearest(starts[hold][-1] + offset) + 1)
    return int(last) + 1


def pack(output, *, osu_dir=p4.history.OSU_DIR):
    """Cache only integer timing and lane data. Read no player labels."""
    table = p4.chart_table().query("split == 'train' or split == 'val'").sort_index()
    offsets = np.r_[0, table.notes.to_numpy(np.int64).cumsum()]
    events = np.empty((offsets[-1], 3), dtype=np.int32)
    frames = np.empty(len(table), dtype=np.int64)
    for i, row in enumerate(table.itertuples()):
        ev = _events(Path(osu_dir) / f"{row.Index}.osu", row.checksum, row.notes)
        events[offsets[i]:offsets[i + 1]] = ev
        frames[i] = _length(ev)
        if (i + 1) % 2000 == 0:
            print("Parsed", i + 1, "charts", flush=True)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, version=1, table_sha256=p4.manifest()["chart_table_sha256"],
                            ids=table.index.to_numpy(np.int64), frames=frames,
                            offsets=offsets, events=events)
    tmp.replace(path)
    print(f"Saved {len(frames)} charts and {len(events)} notes to {path}", flush=True)


# Both representations keep the historical sigma=8ms kernel. Each soft event
# interpolates between two translates, with its two weights summing to one.
_KERNEL = p4.history.charts.gaussian_kernel(8.0, 100)
_RADIUS = len(_KERNEL) // 2
_POSITIONS = np.arange(-_RADIUS, _RADIUS + 2, dtype=np.int32)
_ALPHA = np.arange(10, dtype=np.float32)[:, None] / 10
_WEIGHTS = (1 - _ALPHA) * np.r_[_KERNEL, 0] + _ALPHA * np.r_[0, _KERNEL]


def _pulses(out, lane, times, soft, upper):
    if not times.size:
        return
    n = out.shape[1]
    if soft:
        # A chart's historical length ends at a rounded frame. Fold any
        # out-of-bounds right-hand atom into its left neighbor before smoothing.
        center, frac = np.divmod(np.minimum(times, 10 * (n - 1)), 10)
    else:
        center = _nearest(times)
        frac = np.zeros_like(center)
    pos = center[:, None] + _POSITIONS
    valid = (pos >= 0) & (pos < n)
    index = np.where(valid, lane[:, None] * n + pos, 4 * n)
    # One disposable slot catches the Gaussian tails outside this chart.
    buf = np.zeros(4 * n + 1, dtype=np.float32)
    np.add.at(buf, index.ravel(), _WEIGHTS[frac].ravel())
    np.minimum(buf[:-1].reshape(4, n), upper, out=out)


def _holds(out, lane, starts, ends, soft):
    if not starts.size:
        return
    n = out.shape[1]
    # Integer differences avoid float drift after long streams of holds.
    edges = np.zeros((4, n + 1), dtype=np.int32)
    if soft:
        # Fraction of each [10j,10(j+1)) bin occupied by the hold.
        for times, sign in ((starts, 1), (ends, -1)):
            lo, frac = np.divmod(times, 10)
            np.add.at(edges, (lane, lo), sign * (10 - frac))
            np.add.at(edges, (lane, lo + 1), sign * frac)
    else:
        lo = _nearest(starts)
        hi = np.maximum(lo + 1, _nearest(ends))
        np.add.at(edges, (lane, lo), 10)
        np.add.at(edges, (lane, hi), -10)
    np.cumsum(edges, axis=1, out=edges)
    np.divide(np.minimum(edges[:, :n], 10), 10, out=out)


def rasterize(events, x, p, *, offset=0, soft=False, soft_pool=False):
    """Write active channels and 50 Hz onset mass into unpadded zeroed views."""
    if not 0 <= offset < 20:
        raise ValueError("Expected a phase offset of 0 to 19 milliseconds")
    starts, lanes, ends = events.T
    starts = starts + offset
    hold = ends >= 0
    ends = ends[hold] + offset
    _pulses(x[:4], lanes, starts, soft, 4)
    _holds(x[4:8], lanes[hold], starts[hold], ends, soft)
    _pulses(x[8:12], lanes[hold], ends, soft, 1)
    if soft_pool:
        left, frac = np.divmod(np.minimum(starts, 10 * (x.shape[1] - 1)), 10)
        right = np.minimum(left + 1, x.shape[1] - 1)
        # Integer tenths are exact even for repeated events in one token.
        tenths = np.bincount(left // 2, weights=10 - frac, minlength=len(p))
        tenths += np.bincount(right // 2, weights=frac, minlength=len(p))
        p[:] = tenths / 10
    else:
        p[:] = np.bincount(_nearest(starts) // 2, minlength=len(p))


class RasterCache:
    """H60 chart adapter. The unused history field is None, for Inputs to replace.

    frames holds the reference chart lengths for reproducible batch grouping.
    batch() returns the true, possibly extended lengths for the shifted charts.
    set_step(None) selects the zero-phase evaluation representation. The seed,
    absolute step and chart ID determine each phase independently of batch order.
    """

    def __init__(self, *, soft=False, soft_pool=False, jitter=False, seed=0,
                 archive=None, source=None, osu_dir=p4.history.OSU_DIR):
        self.soft, self.soft_pool = soft, soft_pool
        self.seed, self.jitter, self.step = int(seed), jitter, None
        table = p4.chart_table().query("split == 'train' or split == 'val'").sort_index()
        self.ids = table.index.tolist()
        self.notes = table.notes.to_dict()
        self._training = set(table.index[table.split == "train"])
        self._checksums = table.checksum.to_dict()
        self._directory = Path(osu_dir)
        self._events = {}
        if archive is None:
            source = p4.ChartCache() if source is None else source
            self.frames = {i: source.frames[i] for i in self.ids}
        else:
            with np.load(archive, allow_pickle=False) as data:
                entries, frames, offsets = data["events"], data["frames"], data["offsets"]
                if (data["version"].item() != 1
                        or data["table_sha256"].item() != p4.manifest()["chart_table_sha256"]
                        or not np.array_equal(self.ids, data["ids"])
                        or not np.array_equal(offsets, np.r_[0, table.notes.cumsum()])
                        or entries.shape != (offsets[-1], 3) or entries.dtype != np.int32
                        or frames.shape != (len(table),)):
                    raise ValueError("Wrong SV35 training/validation event archive")
            self.frames = dict(zip(self.ids, frames.tolist()))
            self._events = {i: entries[a:b] for i, a, b in zip(self.ids, offsets, offsets[1:])}
            if any(_length(ev) != self.frames[i] for i, ev in self._events.items()):
                raise ValueError("Archive length differs from final event")
        if source is not None and any(self.frames[i] != source.frames[i] for i in self.ids):
            raise ValueError("Archive and reference frame counts differ")

    def set_step(self, step):
        if step is not None and (not isinstance(step, (int, np.integer)) or step < 0):
            raise ValueError("Expected a nonnegative global step or None")
        self.step = step

    def offset_ms(self, chart):
        if self.step is None or not self.jitter or chart not in self._training:
            return 0
        key = f"{self.seed}/{self.step}/{chart}".encode("ascii")
        return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") % 20

    def events(self, chart):
        if chart not in self._events:
            values = _events(self._directory / f"{chart}.osu", self._checksums[chart],
                             self.notes[chart])
            if _length(values) != self.frames[chart]:
                raise ValueError(f"{chart}: reference frame count mismatch")
            self._events[chart] = values
        return self._events[chart]

    def batch(self, ids):
        import torch
        offsets = [self.offset_ms(i) for i in ids]
        ev = [self.events(i) for i in ids]
        lengths = np.array([_length(v, d) if d else self.frames[i]
                            for i, v, d in zip(ids, ev, offsets)], dtype=np.int64)
        width = (int(lengths.max()) + 19) // 20 * 20
        x = np.zeros((len(ids), 20, width), dtype=np.float32)
        p = np.zeros((len(ids), width // 2), dtype=np.float32)
        for j, (values, offset, n) in enumerate(zip(ev, offsets, lengths)):
            rasterize(values, x[j, :, :n], p[j, :(n + 1) // 2],
                      offset=offset, soft=self.soft, soft_pool=self.soft_pool)
        return torch.from_numpy(x), None, torch.from_numpy(p), torch.from_numpy(lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--osu-dir", type=Path, default=p4.history.OSU_DIR)
    args = parser.parse_args()
    pack(args.output, osu_dir=args.osu_dir)
