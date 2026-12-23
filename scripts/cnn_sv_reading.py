"""Estimate departures from uniform motion in P4 development charts.

Use the piecewise effective speed from the original timing points. No model,
player records, or held-out chart inputs enter this calculation. Intervals and
density are proxies for a player's view, not fitted gameplay parameters.
"""

from __future__ import annotations

import argparse
import hashlib
from multiprocessing import Pool
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data2vec_main.d2v_main.attributes import parse_attributes  # noqa: E402
from dcr.cnn_history_data import OSU_DIR, RUN_DIR  # noqa: E402
from dcr.cnn_history_train import digest, save_file  # noqa: E402
from scripts.cnn_input_train import OD_DIGEST, OD_TABLE  # noqa: E402

OUTPUT = RUN_DIR / "sv_extreme/reading.csv"
COLUMNS = ("motion", "motion_dense", "motion_share")


def measure(t, offsets, values):
    """Return the note mean, note-density-weighted mean and share >=0.5.

    Each onset (count chords, use hold heads) supplies 12 successive 50 ms
    intervals ending at the note. For each interval, integrate actual travel,
    divide by 50 ms, and compare with the chart's median across all of these
    intervals. The per-note score is the RMS of the 12 log2 ratios clipped
    to [-2,2]. Weight motion_dense by the number of onsets within +/-500 ms.
    """
    if t.size == 0 or not np.isfinite(t).all() or (np.diff(t) < 0).any():
        raise ValueError("Expected sorted note onsets")
    if (
        len(offsets) != len(values)
        or (np.diff(offsets) < 0).any()
        or not np.isfinite(offsets).all()
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError("Unexpected effective SV sequence")
    if len(values) < 2 or np.ptp(values) == 0:
        return 0.0, 0.0, 0.0

    # Extend the initial effective speed backwards, as in the CNN rasterizer.
    distance = np.r_[0.0, np.cumsum(values[:-1] * np.diff(offsets))]
    edges = t[:, None] + np.arange(-600.0, 1.0, 50.0)
    idx = np.maximum(0, np.searchsorted(offsets, edges, side="right") - 1)
    positions = distance[idx] + (edges - offsets[idx]) * values[idx]
    speeds = np.diff(positions, axis=1) / 50.0
    if np.any(speeds <= 0):
        raise ValueError("Non-positive interval speed")
    ratios = np.log2(speeds / np.median(speeds)).clip(-2.0, 2.0)
    severity = np.sqrt(np.mean(ratios**2, axis=1))
    density = np.searchsorted(t, t + 500.0, side="right") - np.searchsorted(
        t, t - 500.0
    )
    return (
        severity.mean(),
        np.average(severity, weights=density),
        (severity >= 0.5).mean(),
    )


def profile(item):
    bid, checksum = item
    path = OSU_DIR / f"{bid}.osu"
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != checksum:
        raise ValueError(f"Changed chart {bid}")
    attrs = parse_attributes.__wrapped__(path)
    try:
        # Match the range of the CNN's log2(SV)/2 channel, including
        # malformed negative multipliers. Keep the original timing resolution.
        return measure(attrs.t_ms, attrs.sv_off, attrs.sv_val.clip(1 / 8, 8))
    except ValueError as exc:
        raise ValueError(f"Chart {bid}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if digest(OD_TABLE) != OD_DIGEST:
        raise ValueError("Unexpected P4 development chart list")
    dev = (
        pd.read_csv(OD_TABLE, usecols=["beatmap_id", "split", "checksum"])
        .set_index("beatmap_id", verify_integrity=True)
        .sort_index()
    )
    if dev.split.value_counts().to_dict() != {"train": 10993, "val": 2113}:
        raise ValueError("Unexpected development splits")
    scores = []
    with Pool(args.workers) as pool:
        for row in pool.imap(profile, dev.checksum.items(), chunksize=16):
            scores.append(row)
            if len(scores) % 1000 == 0:
                print(len(scores), flush=True)
    frame = pd.DataFrame(scores, index=dev.index, columns=COLUMNS)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite severity")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save_file(OUTPUT, lambda path: frame.to_csv(path))
    print(OUTPUT, len(frame))
    print(frame.groupby(dev.split).quantile([0.95, 0.975, 0.99]))


if __name__ == "__main__":
    main()
