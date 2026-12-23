"""P4 validation replay. No player outcomes or test chart inputs are needed."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_input import InputCNN  # noqa: E402
from dcr.cnn_history import square_threshold  # noqa: E402
from scripts import cnn_rf_train as rf  # noqa: E402

OUT = rf.data.RUN_DIR / "sv_filter"
ARMS = ("no_kiai", "no_scroll_kiai", "H60")
digest = rf.train.digest


def checkpoint(arm, seed):
    root = rf.OUTPUT if arm == "H60" else rf.old.OUTPUT
    return root / str(seed) / arm / "final.pt"


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), OUT / "replay_inputs.json"]
    hashes = {}
    for p in [rf.STATS, rf.old.OD_TABLE, rf.data.CACHE_DIR / "index.json",
              *(ROOT / ("dcr/" + name + ".py") for name in
                ("cnn_history", "cnn_input", "cnn_rf", "cnn_rf_attention", "cnn_history_data"))]:
        hashes[str(p.relative_to(ROOT))] = digest(p)
    for seed in range(3):
        for arm in ARMS:
            p = checkpoint(arm, seed)
            row = json.loads(p.with_name("result.json").read_text())
            assert (row["arm"], row["seed"]) == (arm, seed)
            assert row["cache_sha256"] == hashes[str((rf.data.CACHE_DIR / "index.json").relative_to(ROOT))]
            assert row["val_scores_sha256"] == digest(p.with_name("val_scores.csv"))
            assert row["checkpoint_sha256"] == digest(p)
            hashes[str(p.relative_to(ROOT))] = row["checkpoint_sha256"]
            if arm != "H60":
                files.append(p)
    rf.train.dump(OUT / "replay_inputs.json", hashes)
    (OUT / "FILES").write_text("".join(f"{p.relative_to(ROOT)}\n" for p in files))


def flat_input(x):
    # Keep the initial marker if present. An already unit-speed chart is unchanged.
    flat = x.clone()
    flat[:,17] = 0
    pulse = flat[:,18]
    pulse.mul_(pulse.float().cumsum(1) <= 1)
    return flat


@torch.inference_mode()
def replay(device):
    for name, h in json.loads((OUT / "replay_inputs.json").read_text()).items():
        if digest(ROOT/name) != h:
            raise ValueError(f"Unexpected file {name}")
    cache = rf.data.ChartCache(rf.data.CACHE_DIR)
    od = pd.read_csv(rf.old.OD_TABLE, float_precision="round_trip").query("split == 'val'")
    od = od.set_index("beatmap_id", verify_integrity=True).od.sort_index()
    ids = od.index.tolist()
    assert len(ids) == 2113
    stats = json.loads(rf.STATS.read_text())
    models = {}
    scaler = None
    for arm in ARMS:
        for seed in range(3):
            saved = torch.load(checkpoint(arm, seed), weights_only=True, map_location="cpu")
            assert saved["config"]["seed"] == seed and saved["config"]["arm"] == arm
            if arm == "H60":
                model = rf.ReceptiveCNN(arm, seed, stats)
                if scaler is not None:
                    assert saved["config"]["scaler"] == scaler
                scaler = saved["config"]["scaler"]
            else:
                model = InputCNN(arm, seed)
            model.load_state_dict(saved["model"])
            models[f"{arm}_{seed}"] = model.to(device).eval()
    z = ((od - scaler["mean"])/scaler["std"]).astype(np.float32)
    inputs = rf.old.Inputs(cache, z.to_dict())
    out = pd.DataFrame(index=od.index)
    seen, start = 0, time.monotonic()
    print("Validation only", len(ids), device, torch.__version__, flush=True)
    for batch in rf.train.groups(ids, cache.frames, 110000):
        x, od_batch, p, lengths = [v.to(device) for v in inputs.batch(batch)]
        flat = flat_input(x)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for name, model in models.items():
                if name.startswith("H60"):
                    out.loc[batch, name] = model(x, od_batch, p, lengths).cpu().numpy().astype(float)
                    out.loc[batch, "flat_"+name] = model(flat, od_batch, p, lengths).cpu().numpy().astype(float)
                else:
                    score, info = model(x, od_batch, p, lengths, return_details=True)
                    out.loc[batch, "orig_"+name] = score.cpu().numpy().astype(float)
                    out.loc[batch, name] = square_threshold(info["r"], p, delta=.4**2)[0].cpu().numpy().astype(float)
        seen += len(batch)
        if seen//300 > (seen-len(batch))//300 or seen == len(ids):
            print(seen, time.monotonic()-start, torch.cuda.max_memory_allocated()/2**30, flush=True)
    if not np.isfinite(out.values).all():
        raise ValueError("Invalid score")
    rf.train.save_file(OUT/"replay.csv", lambda file: out.to_csv(file))
    rf.train.dump(OUT/"replay.json", dict(source=digest(__file__), device=str(device), torch=str(torch.__version__),
                  inputs=digest(OUT/"replay_inputs.json"), output=digest(OUT/"replay.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "cuda", "cpu"))
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "prepare":
        prepare()
    else:
        if args.mode == "cuda":
            torch.cuda.set_per_process_memory_fraction(min(1., 2.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        replay(torch.device(args.mode))
