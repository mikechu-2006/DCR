"""Frozen SV35 CPU local scores in original note order, no player data needed."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4  # noqa: E402
from dcr import cnn_sv35_raster as raster  # noqa: E402
from scripts import cnn_sv35_train as train  # noqa: E402

ARMS = ("H60", "M", "L", "XL")
MODELS = tuple(f"{arm}_{seed}" for seed in range(3) for arm in ARMS)
ROOT = p4.RUN_DIR / "length"


def frozen(name, stats, stats_sha256):
    arm, number = name.split("_")
    seed = int(number)
    folder = ROOT / number / arm
    cfg = json.loads((folder / "config.json").read_text())
    if (cfg["protocol"] != p4.PROTOCOL or cfg["sv"] or cfg["od_input"] != "head"
            or cfg["stats_sha256"] != stats_sha256
            or cfg["arm"] != arm or cfg["seed"] != seed or cfg["stage"] != "joint"
            or cfg["scaler"] != stats["scaler"] or cfg["scale"] != 0.4):
        raise ValueError(f"Unexpected model {name}")
    state, _ = train.rf.load_checkpoint(folder, cfg)
    model = train.NoSV(arm, seed, stats)
    model.load_state_dict(state)
    return model.eval()


def chart(row, scaler):
    events = raster._events(p4.history.OSU_DIR / f"{row.Index}.osu", row.checksum, row.notes)
    n = raster._length(events)
    width = (n + 19) // 20 * 20
    x = np.zeros((1, 20, width), dtype=np.float32)
    p = np.zeros((1, width // 2), dtype=np.float32)
    raster.rasterize(events, x[0, :, :n], p[0, :(n + 1) // 2])
    ix = np.rint(events[:, 0] / 10).astype(np.int64) // 2
    np.testing.assert_array_equal(np.bincount(ix, minlength=p.shape[1]), p[0])
    od = torch.tensor([(row.od - scaler["mean"]) / scaler["std"]], dtype=torch.float32)
    return (torch.from_numpy(x), od, torch.from_numpy(p), torch.tensor([n])), ix


@torch.inference_mode()
def export(ids, names, out):
    started = time.monotonic()
    table = p4.chart_table().loc[ids]
    raw = (ROOT / "stats.json").read_bytes()
    stats, stats_sha256 = json.loads(raw), hashlib.sha256(raw).hexdigest()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    charts = [(row.Index, *chart(row, stats["scaler"])) for row in table.itertuples()]
    print("Rasterized", len(charts), int(table.notes.sum()), "notes", flush=True)
    for name in names:
        model = frozen(name, stats, stats_sha256)
        values = {}
        for i, (key, inputs, ix) in enumerate(charts, 1):
            _, info = model(*inputs, return_details=True)
            scores = info["r"][0].numpy()[ix]
            if not np.isfinite(scores).all():
                raise ValueError(f"Invalid local scores for chart {key}")
            values[str(key)] = scores
            if i % 50 == 0 or i in (1, len(charts)):
                print(name, i, f"{time.monotonic() - started:.1f}s", flush=True)
        path = out / f"{name}.npz"
        temp = path.with_suffix(f".{os.getpid()}.partial")
        with temp.open("wb") as file:
            np.savez(file, **values)
        with np.load(temp, allow_pickle=False) as data:
            if set(data.files) != set(values):
                raise ValueError("Unexpected chart IDs in output")
            for k, v in values.items():
                np.testing.assert_array_equal(data[k], v)
        temp.replace(path)
        print("Saved", path.name, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=Path, help="Plain text, one beatmap ID per line")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", type=Path, default=p4.RUN_DIR / "personal")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    ids = [int(s.strip()) for s in args.ids.read_text().splitlines() if s.strip()]
    if not ids or len(ids) != len(set(ids)):
        parser.error("Expected a nonempty list of unique chart IDs")
    export(ids, args.models, args.out)
