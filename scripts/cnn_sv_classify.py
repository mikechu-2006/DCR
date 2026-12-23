"""Evaluate the chart-only SV candidates on a batch of 4K .osu files.

Supply both versions in the same invocation to make a possible twin visible.
No checkpoint, player records or labels are required. This reports flags and
never modifies charts. With --verify-development, check all development files
against the independent cached feature calculations.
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
from dcr import cnn_history_data as data  # noqa: E402
from scripts.cnn_input_export_od import read_od  # noqa: E402
from scripts.cnn_sv_filter_features import measure as frequency  # noqa: E402
from scripts.cnn_sv_reading import measure as motion  # noqa: E402


def fingerprint(raw):
    """Hash onset x position, onset time and hold end, preserving chords."""
    body = raw.split(b"[HitObjects]", 1)[1]
    notes = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith(b"["):
            break
        if not line or not line[:1].isdigit():
            continue
        parts = line.split(b",")
        end = int(parts[5].split(b":", 1)[0]) if int(parts[3]) & 128 else 0
        notes.append((int(parts[0]), int(parts[2]), end))
    if not notes:
        raise ValueError("Chart without notes")
    return hashlib.sha256(np.asarray(sorted(notes), dtype="<i8").tobytes()).hexdigest()


def measure(item):
    label, path, checksum, split = item
    raw = path.read_bytes()
    od = read_od(path, checksum or hashlib.md5(raw, usedforsecurity=False).hexdigest())
    events, frames = data.charts.parse_chart.__wrapped__(str(path))
    attrs = data.attributes.parse_attributes.__wrapped__(str(path))
    if len(events) != attrs.n_notes:
        raise ValueError(f"Note count mismatch: {path}")
    times = np.floor(attrs.t_ms / 10).astype(int)
    onsets = np.bincount(times, minlength=frames)
    x = data.attributes.build_attribute_window(attrs, 0, frames, spec=data._SPEC)
    assert tuple(data._SPEC.names[17:19]) == ("sv", "sv_change")
    profile = frequency(x[9], x[10], onsets)
    _, severity, _ = motion(attrs.t_ms, attrs.sv_off, attrs.sv_val.clip(1 / 8, 8))
    return dict(
        chart=label,
        split=split,
        od=od,
        frames=frames,
        notes=attrs.n_notes,
        fingerprint=fingerprint(raw),
        motion_dense=severity,
        big_active_rate=profile["big_active_rate"],
        sv_range=profile["sv_range"],
        big_changes=profile["big_changes"],
        exposure_4=profile["exposure_4"],
    )


def classify(rows):
    f = pd.DataFrame(rows).set_index("chart", verify_integrity=True)
    group = ["split", "od", "frames", "notes", "fingerprint"]
    has_flat = f.groupby(group).sv_range.transform("min") == 0
    f["twin"] = (f.big_changes > 0) & has_flat
    f["frequency"] = f.big_active_rate >= 4.0
    f["content_only"] = f.twin | (f.frequency & (f.motion_dense >= 0.4))
    f["motion_only"] = f.twin | (f.motion_dense >= 0.4)
    f["motion50"] = f.twin | (f.frequency & (f.motion_dense >= 0.5))
    f["repeat50"] = f.twin | (f.frequency & (f.exposure_4 >= 0.5))
    f["motion_or_repeat"] = f.motion_only | f.repeat50
    return f


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    parser.add_argument("--verify-development", action="store_true")
    parser.add_argument("--workers", type=int, default=1, choices=[1, 2, 3, 4])
    args = parser.parse_args()
    if bool(args.paths) == args.verify_development:
        parser.error("Choose either a list of .osu paths or --verify-development")
    if args.verify_development:
        od = pd.read_csv(data.RUN_DIR / "input_od.csv", index_col="beatmap_id")
        assert od.index.is_unique and od.split.value_counts().to_dict() == dict(
            train=10993, val=2113
        )
        files = [
            (bid, data.OSU_DIR / f"{bid}.osu", row.checksum, row.split)
            for bid, row in od.iterrows()
        ]
    else:
        files = [(str(path), path, None, "batch") for path in args.paths]
    if args.workers == 1:
        result = classify([measure(item) for item in files])
    else:
        with Pool(args.workers) as pool:
            result = classify(list(pool.imap(measure, files, chunksize=16)))
    if args.verify_development:
        ref = pd.read_csv(
            data.RUN_DIR / "sv_extreme/candidate_flags.csv",
            index_col="beatmap_id",
            float_precision="round_trip",
        ).loc[result.index]
        for key in ("big_active_rate", "exposure_4", "motion_dense"):
            np.testing.assert_allclose(result[key], ref[key], atol=1e-9, rtol=1e-9)
        for key, expected in [
            ("twin", "structural"),
            ("content_only", "content_only"),
            ("motion_only", "motion_only"),
            ("repeat50", "repeat_only"),
            ("motion_or_repeat", "motion_or_repeat"),
            ("motion50", "active_motion50_twin"),
        ]:
            np.testing.assert_array_equal(result[key], ref[expected])
        print(
            "Verified",
            len(result),
            "charts",
            result[["twin", "content_only", "motion50", "repeat50"]].sum().to_dict(),
        )
    else:
        result.drop(columns=["fingerprint", "split"]).to_csv(sys.stdout)


if __name__ == "__main__":
    run()
