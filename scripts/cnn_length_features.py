"""Outcome-free chart descriptors for duration-stratified P4 comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data2vec_main.d2v_main.charts import parse_chart
from dcr.cnn_history_data import MANIFEST, OSU_DIR
from scripts.cnn_input_export_od import META, read_od

HZ = 100


def _chart(bid, checksum):
    path = OSU_DIR / f"{bid}.osu"
    od = read_od(path, checksum)  # Verifies the raw bytes against the pinned MD5.
    events, frames = parse_chart.__wrapped__(str(path), HZ)
    if not events or events[0].t < 0:
        raise ValueError(f"{bid}: missing notes or negative onset")
    t = np.fromiter((e.t for e in events), np.int64, count=len(events))
    active = frames - t[0]
    nps = len(t) * HZ / active
    indices = np.arange(len(t))

    def peak_ratio(seconds):
        width = min(seconds * HZ, active)
        peak = (np.searchsorted(t, t + width) - indices).max()
        return (peak * HZ / width) / nps

    # Taps occupy one frame. Hold ends are exclusive. Running maxima account
    # for overlapping holds, including a hold spanning several shorter notes.
    ends = np.fromiter((e.end if e.end is not None else e.t + 1 for e in events),
                       np.int64, count=len(events))
    gaps = t[1:] - np.maximum.accumulate(ends)[:-1]
    counts = np.unique(t, return_counts=True)[1]
    return dict(seconds=frames / HZ, active_seconds=active / HZ,
                nps=nps, notes=len(t), od=od,
                ln_fraction=sum(e.end is not None for e in events) / len(t),
                chord_fraction=counts[counts > 1].sum() / len(t),
                gap_fraction=gaps[gaps >= HZ].sum() / active,
                peak_to_mean=peak_ratio(2), peak16_to_mean=peak_ratio(16),
                peak60_to_mean=peak_ratio(60))


def features(ids):
    """Return one row per requested beatmap, preserving the caller's order.

    seconds counts the full 100 Hz raster. active_seconds drops leading silence.
    nps counts notes (including simultaneous presses) per active second. Each
    peak ratio divides maximum sliding-window NPS by nps, using the full active
    span for shorter charts. ln_fraction and chord_fraction are shares of notes
    that are holds and that share an onset frame, respectively. gap_fraction
    counts the share of the active span in internal gaps of at least one second
    with neither onsets nor sustained holds. family is the P4 beatmapset ID.
    """
    index = pd.Index(ids, name="beatmap_id")
    if index.empty or not index.is_unique or index.hasnans:
        raise ValueError("Expected a nonempty list of unique chart IDs")
    checksums = pd.read_csv(MANIFEST).set_index("beatmap_id", verify_integrity=True).checksum.loc[index]
    meta = pd.read_csv(META, usecols=["beatmap_id", "beatmapset_id", "checksum", "diff_overall"])
    meta = meta.set_index("beatmap_id", verify_integrity=True).loc[index]
    if not checksums.equals(meta.checksum) or not (meta.beatmapset_id > 0).all():
        raise ValueError("Mapset metadata do not match chart versions")
    table = pd.DataFrame([_chart(bid, md5) for bid, md5 in checksums.items()], index=index)
    table["family"] = meta.beatmapset_id.astype(np.int64)
    np.testing.assert_allclose(table.od, meta.diff_overall, atol=1e-6, rtol=0)
    return table
