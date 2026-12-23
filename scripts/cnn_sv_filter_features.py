"""Measure SV changes and note exposure on the 100 Hz P4 development charts.

The development-only OD table provides the locked list of IDs and splits. No
outcome table is needed. The raw pulse column can include an initial timing
marker. Material changes instead use differences in the encoded SV channel.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_train import digest, save_file  # noqa: E402
from scripts.cnn_input_train import OD_DIGEST, OD_TABLE  # noqa: E402

HZ = 100
OUTPUT = data.RUN_DIR / "sv_filter/features.csv"


def measure(sv, pulse, onsets):
    """Count every onset including chords. Windows have exactly 100 or 1000 frames.

    For a note at t the exposure window is [t-99, t]. Equivalently a change
    at u is active if at least one note occurs in [u, u+99]. Nonoverlapping
    blocks start at t=0 and include the final partial block. Active blocks
    refer to the position of exposed notes, not preceding changes.
    """
    n = len(sv)
    changes = np.flatnonzero(np.abs(np.diff(sv)) > .1) + 1
    times = np.flatnonzero(onsets)
    weights = onsets[times]
    notes = int(weights.sum())
    if n == 0 or notes == 0 or len(pulse) != n or len(onsets) != n:
        raise ValueError("Invalid chart geometry or empty note grid")
    pulses = int(pulse.sum())
    result = dict(n_frames=n, notes=notes, pulses=pulses, sv_rate=pulses*HZ/n,
                  big_changes=len(changes), big_rate=len(changes)*HZ/n,
                  sv_range=float(np.ptp(sv)))
    if not len(changes):
        return dict(result, seconds_with_change=0, peak10=0, exposure_1s=0., exposure_4=0.,
                    big_active=0, big_active_rate=0., active_seconds_with_change=0,
                    active_blocks10=0, active_block_fraction=0.)
    end = np.searchsorted(changes, changes + 10*HZ)
    prior = np.searchsorted(changes, times+1) - np.searchsorted(changes, times+1-HZ)
    active = changes[np.searchsorted(times, changes+HZ) > np.searchsorted(times, changes)]
    covered = prior > 0
    blocks = np.unique(times[covered] // (10*HZ)).size
    return dict(result,
                seconds_with_change=np.unique(changes // HZ).size,
                peak10=int((end-np.arange(len(changes))).max()),
                exposure_1s=float(weights[covered].sum())/notes,
                exposure_4=float(weights[prior >= 4].sum())/notes,
                big_active=len(active), big_active_rate=len(active)*HZ/n,
                active_seconds_with_change=np.unique(active // HZ).size,
                active_blocks10=blocks,
                active_block_fraction=blocks/np.unique(times // (10*HZ)).size)


def profile(cache, bid):
    x, h, mass, lengths = cache.batch([bid])
    n = int(lengths[0])
    sv, pulse = x[0, 17:19, :n].numpy()
    # The history grid stores exact counts at 10 ms resolution. The regular
    # CNN onset channels are Gaussian-smoothed and cannot directly count taps.
    onsets = h[0, 0::3, :n].numpy().sum(axis=0, dtype=np.int64)
    result = measure(sv, pulse, onsets)
    if result["notes"] != cache.notes[bid] or int(mass.sum()) != result["notes"]:
        raise ValueError(f"Onset counts disagree for {bid}")
    return result


def main():
    if digest(OD_TABLE) != OD_DIGEST:
        raise ValueError("Unexpected development chart list")
    table = pd.read_csv(OD_TABLE, usecols=["beatmap_id", "split"]).set_index(
        "beatmap_id", verify_integrity=True).sort_index()
    if table.split.value_counts().to_dict() != {"train": 10993, "val": 2113}:
        raise ValueError("Unexpected P4 development coverage")
    cache = data.ChartCache(data.CACHE_DIR)
    if tuple(data._SPEC.names[17:19]) != ("sv", "sv_change"):
        raise ValueError("Unexpected channel ordering")
    rows = []
    for bid in table.index:
        rows.append(profile(cache, bid))
        if len(rows) % 2000 == 0:
            print("Profiled", len(rows), flush=True)
    frame = table.join(pd.DataFrame(rows, index=table.index), validate="one_to_one")
    ref = pd.read_csv(data.RUN_DIR / "input_ablation/val_sv_profile.csv").set_index(
        "id", verify_integrity=True).sort_index()
    val = frame.loc[frame.split == "val"]
    np.testing.assert_array_equal(val.index, ref.index)
    np.testing.assert_array_equal(val.n_frames, ref.frames)
    np.testing.assert_array_equal(val.pulses, ref.pulses)
    np.testing.assert_allclose(val.sv_range, ref.sv_range, rtol=1e-6, atol=1e-7)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    save_file(OUTPUT, lambda p: frame.to_csv(p))
    print(OUTPUT, len(frame), "verified", len(ref), "validation charts")
    print(frame.assign(frequent=frame.sv_rate >= 1).groupby("split").frequent.sum())


if __name__ == "__main__":
    main()
