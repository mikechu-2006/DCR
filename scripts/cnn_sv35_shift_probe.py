"""Frozen SV35 H60 phase probe. Run python -B scripts/cnn_sv35_shift_probe.py.

For each original onset, read r at its own pooling token in every shifted chart.
Report ranges in raw difficulty units. Both input modes use hard onset pooling.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_sv35_raster as raster  # noqa: E402
from scripts import cnn_sv35_train as base  # noqa: E402

# First four validation IDs with original raster length in [55, 65] seconds.
CHARTS = (716207, 716208, 716937, 1310851)
PRE_ROLL = 200


def shifted(events, delta, anchor):
    """Keep the hold sentinel intact. The output time axis starts at origin."""
    ev = events.copy()
    ev[:, 0] += delta
    hold = ev[:, 2] >= 0
    ev[hold, 2] += delta
    origin = int(ev[0, 0]) - PRE_ROLL if anchor else 0
    ev[:, 0] -= origin
    ev[hold, 2] -= origin
    return ev


@torch.inference_mode()
def probe(model, events, od, *, soft, anchor):
    views = [shifted(events, delta, anchor) for delta in range(20)]
    lengths = np.array([raster._length(v) for v in views], dtype=np.int64)
    width = (int(lengths.max()) + 19) // 20 * 20
    x = np.zeros((len(views), 20, width), dtype=np.float32)
    p = np.zeros((len(views), width // 2), dtype=np.float32)
    token = np.empty((len(views), len(events)), dtype=np.int64)
    for i, (v, n) in enumerate(zip(views, lengths)):
        raster.rasterize(v, x[i, :, :n], p[i, :(n + 1) // 2], soft=soft, soft_pool=False)
        token[i] = raster._nearest(v[:, 0]) // 2
        np.testing.assert_array_equal(np.bincount(token[i], minlength=p.shape[1]), p[i])
    if anchor and any(np.any(a != a[:1]) for a in (x, p, lengths, token)):
        raise ValueError("Anchored raster, mask or note mapping changed across shifts")
    score, info = model(torch.from_numpy(x), torch.full((len(views),), float(od)),
                        torch.from_numpy(p), torch.from_numpy(lengths), return_details=True)
    local = info["r"].gather(1, torch.from_numpy(token)).numpy()
    ranges = np.ptp(local, axis=0)
    chart_range = float(np.ptp(score.numpy()))
    if anchor and max(chart_range, float(ranges.max())) > 1e-6:
        raise ValueError("Anchored predictions changed across shifts")
    return chart_range, ranges.mean(dtype=np.float64)


def main():
    torch.set_num_threads(2)
    folder = base.OUTPUT / "0" / "H60"
    cfg = json.loads((folder / "config.json").read_text())
    state, _ = base.rf.load_checkpoint(folder, cfg)
    if (cfg["protocol"] != p4.PROTOCOL or cfg["arm"] != "H60" or cfg["seed"] != 0
            or cfg["sv"] or base.train.digest(base.moments.STATS) != cfg["stats_sha256"]):
        raise ValueError("Expected the original SV35 seed 0 H60 and training statistics")
    model = base.NoSV("H60", 0, json.loads(base.moments.STATS.read_text())).eval()
    model.load_state_dict(state)
    charts = p4.chart_table().query("split == 'val'").loc[list(CHARTS)]
    scaler = cfg["scaler"]
    print("beatmap_id,onsets,input,origin,chart_range,mean_onset_range", flush=True)
    for row in charts.itertuples():
        path = p4.history.OSU_DIR / f"{row.Index}.osu"
        events = raster._events(path, row.checksum, row.notes)
        od = (row.od - scaler["mean"]) / scaler["std"]
        for soft in (False, True):
            for anchor in (False, True):
                span, local = probe(model, events, od, soft=soft, anchor=anchor)
                print(row.Index, len(events), "soft" if soft else "hard",
                      "first-200ms" if anchor else "original",
                      f"{span:.8f}", f"{local:.8f}", sep=",", flush=True)


if __name__ == "__main__":
    main()
