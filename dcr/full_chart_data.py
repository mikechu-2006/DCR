"""Full-chart segment utilities for DCR raw-token pretraining.

The chart is a 20-channel 100 Hz piano roll; the conv stem produces one token
per 20 ms (50 Hz).  Segments are obtained by trimming obviously sparse
head/tail bins and then splitting the remaining span into equal pieces of at
most 21,000 tokens (420 s).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from d2v_main.attributes import build_attribute_window
from d2v_main.charts import build_window


@dataclass(frozen=True)
class Segment:
    beatmap_id: int
    segment_idx: int
    n_segments: int
    start_frame: int
    end_frame: int
    n_tokens: int


def trim_bounds(events, n_frames: int, frame_hz: int = 100,
                bin_sec: float = 5.0, smooth_bins: int = 3,
                sparse_frac: float = 0.30) -> tuple[float, float]:
    """Return [start_sec, end_sec] after head/tail sparse-bin trimming.

    Density is note onsets per second in 5 s bins, smoothed by a centred
    3-bin (15 s) moving average.  Leading/trailing bins below
    sparse_frac * max(smoothed density) are dropped.  The retained interval is
    the union of the kept bins, so it may include a few seconds of boundary
    silence; this is deliberate (it matches the segment-level definition).
    """
    n_frames = int(n_frames)
    if n_frames <= 0:
        return 0.0, 0.0
    t = np.fromiter((e.t for e in events), dtype=np.float64, count=len(events))
    t = t / float(frame_hz)
    dur = n_frames / float(frame_hz)
    if t.size == 0:
        return 0.0, dur

    b = float(bin_sec)
    nb = max(1, int(math.ceil(dur / b)))
    idx = np.minimum((t / b).astype(np.int64), nb - 1)
    counts = np.bincount(idx, minlength=nb).astype(np.float64)
    edges = np.arange(nb + 1) * b
    lengths = np.minimum(edges[1:], dur) - edges[:-1]
    lengths = np.maximum(lengths, 1e-9)
    dens = counts / lengths

    if smooth_bins and smooth_bins > 1 and nb >= smooth_bins:
        pad = smooth_bins // 2
        padded = np.pad(dens, (pad, pad), mode="edge")
        kernel = np.ones(smooth_bins, dtype=np.float64) / float(smooth_bins)
        dens_s = np.convolve(padded, kernel, mode="valid")
    else:
        dens_s = dens

    max_d = float(dens_s.max())
    keep = dens_s >= float(sparse_frac) * max_d
    if not keep.any():
        keep[int(np.argmax(dens_s))] = True
    first = int(np.argmax(keep))
    last = int(len(keep) - 1 - np.argmax(keep[::-1]))
    start = first * b
    end = min(dur, (last + 1) * b)
    if end <= start:
        end = min(dur, start + b)
    return float(start), float(end)


def equal_segments(start_sec: float, end_sec: float,
                   max_sec: float = 420.0) -> list[tuple[float, float]]:
    """Split [start_sec, end_sec] into equal pieces of length <= max_sec."""
    start_sec = float(max(0.0, start_sec))
    end_sec = float(max(start_sec, end_sec))
    span = end_sec - start_sec
    if span <= 0:
        return [(start_sec, start_sec)]
    k = max(1, int(math.ceil(span / float(max_sec))))
    step = span / k
    return [(start_sec + i * step, start_sec + (i + 1) * step) for i in range(k)]


def judgement_mass(events, n_tokens: int, start_frame: int = 0, end_frame=None, frame_hz: int = 100) -> np.ndarray:
    """Per-token judgement mass p_i for one *segment*.

    tap: 1.0 at onset token; hold: 0.5 at head token and 0.5 at tail token.
    Multiple judgements on the same token add.  This matches the repository's
    n_notes / ACC-contribution convention.

    start_frame/end_frame define the segment in original chart coordinates.
    Event positions are shifted into segment-local token indices; events (or
    hold endpoints) outside [start_frame, end_frame) are dropped instead of
    being clipped onto the last token.  The default covers 2*n_tokens frames.
    """
    n_tokens = max(1, int(n_tokens))
    start_frame = max(0, int(start_frame))
    if end_frame is None:
        end_frame = start_frame + 2 * n_tokens
    end_frame = int(end_frame)

    p = np.zeros(n_tokens, dtype=np.float32)

    def add(frame: int, mass: float) -> None:
        if start_frame <= frame < end_frame:
            i = min(n_tokens - 1, max(0, (frame - start_frame) // 2))
            p[i] += mass

    for e in events:
        if e.end is None:
            add(int(e.t), 1.0)
        else:
            add(int(e.t), 0.5)
            add(int(e.end), 0.5)
    return p


def build_roll(cache, beatmap_id: int, start_frame: int,
               end_frame: int) -> np.ndarray | None:
    """Build one full-chart segment's 20-channel 100 Hz roll, shape (C, frames)."""
    events, n_frames = cache.get(int(beatmap_id))
    start_frame = max(0, int(start_frame))
    end_frame = min(int(n_frames), int(end_frame))
    if end_frame <= start_frame:
        return None
    frames = end_frame - start_frame
    window = build_window(events, start_frame, frames, cache.frame_hz, cache.sigma_ms)
    if cache.use_attributes:
        attrs = cache.get_attrs(int(beatmap_id))
        if attrs is not None:
            block = build_attribute_window(
                attrs, start_frame, frames, cache.frame_hz, cache.spec, cache.sigma_ms)
        else:
            block = np.zeros((cache.spec.n_channels - 8, frames), np.float32)
        window = np.concatenate([window, block], axis=0)
    return np.ascontiguousarray(window, dtype=np.float32)
