"""Replay fixed RF15 checkpoints for the common fixed180 holdout. No labels on GPU."""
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
from scripts import cnn_rf_train as rf  # noqa: E402

ARMS = ("H60", "M", "L", "XL")
RUN = rf.OUTPUT / "length_test"
digest = rf.train.digest


def prepare():
    from scripts.cnn_input_export_od import read_od
    cache = rf.data.ChartCache(rf.data.CACHE_DIR)
    ids = sorted(pd.read_parquet(rf.data.SPLIT, columns=["beatmap_id"],
                                 filters=[("split", "==", "test")]).beatmap_id.unique())
    checksums = pd.read_csv(rf.data.MANIFEST).set_index("beatmap_id", verify_integrity=True).checksum
    dev = pd.read_csv(rf.old.OD_TABLE, float_precision="round_trip").set_index("beatmap_id")
    assert len(ids) == 1357 and not set(ids) & set(dev.index) and set(ids) | set(dev.index) == set(cache.ids)
    od = [read_od(rf.data.OSU_DIR / f"{i}.osu", checksums.at[i]) for i in ids]
    # Include an evenly spaced validation sample, covering several lengths.
    val = dev.loc[dev.split == "val"].copy()
    val["frames"] = [cache.frames[i] for i in val.index]
    sample = val.sort_values("frames").iloc[np.linspace(0, len(val)-1, 64).astype(int)]
    frame = pd.concat([pd.DataFrame(dict(od=od, split="test"), index=ids), sample[["od", "split"]]])
    frame.index.name = "beatmap_id"
    RUN.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RUN / "od.csv")
    checks = dict(cache=digest(rf.data.CACHE_DIR / "index.json"), stats=digest(rf.STATS),
                  od=digest(RUN / "od.csv"), models={})
    files = [Path(__file__), RUN / "od.csv", RUN / "check.json"]
    for arm in ARMS:
        for seed in range(3):
            folder = rf.OUTPUT / str(seed) / arm
            row = json.loads((folder / "result.json").read_text())
            cfg = json.loads((folder / "config.json").read_text())
            rf.load_checkpoint(folder, cfg)
            assert (cfg["arm"], cfg["seed"], cfg["views"], cfg["scale"], cfg["stage"]) == (
                arm, seed, rf.data.SCHEDULES[seed][-1][1], .4, "joint")
            assert cfg["cache_sha256"] == checks["cache"] and cfg["stats_sha256"] == checks["stats"]
            assert cfg["od_sha256"] == digest(rf.old.OD_TABLE)
            assert cfg["model_sha256"] == digest(ROOT / "dcr/cnn_rf.py")
            if arm == "H60":
                assert cfg["attention_sha256"] == digest(ROOT / "dcr/cnn_rf_attention.py")
            checks["models"][f"{arm}_{seed}"] = row["checkpoint_sha256"]
            if arm != "H60":
                files.append(folder / "final.pt")
    rf.train.dump(RUN / "check.json", checks)
    (RUN / "FILES").write_text("".join(f"{p.relative_to(ROOT)}\n" for p in files))
    print(len(ids), "test charts,", len(sample), "validation replay charts", max(map(cache.frames.get, ids)))


@torch.inference_mode()
def predict(device):
    checks = json.loads((RUN / "check.json").read_text())
    assert checks["od"] == digest(RUN / "od.csv") and checks["stats"] == digest(rf.STATS)
    assert checks["cache"] == digest(rf.data.CACHE_DIR / "index.json")
    stats = json.loads(rf.STATS.read_text())
    table = pd.read_csv(RUN / "od.csv", float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    cache = rf.data.ChartCache(rf.data.CACHE_DIR)
    ids = table.index.tolist()
    models, scaler = {}, None
    for arm in ARMS:
        for seed in range(3):
            name = f"{arm}_{seed}"
            path = rf.OUTPUT / str(seed) / arm / "final.pt"
            assert digest(path) == checks["models"][name]
            saved = torch.load(path, weights_only=True, map_location="cpu")
            cfg = saved["config"]
            if scaler is not None:
                assert cfg["scaler"] == scaler
            scaler = cfg["scaler"]
            model = rf.ReceptiveCNN(arm, seed, stats)
            model.load_state_dict(saved["model"])
            models[name] = model.eval().to(device)
    assert scaler is not None
    z = ((table.od - scaler["mean"])/scaler["std"]).astype(np.float32)
    inputs = rf.old.Inputs(cache, z.to_dict())
    out = pd.DataFrame(index=table.index, data={"n_frames": [cache.frames[i] for i in ids], "split": table.split})
    start, seen = time.monotonic(), 0
    print("Ready", len(ids), len(models), device, torch.__version__, flush=True)
    for batch in rf.train.groups(ids, cache.frames, 110000):
        x, od, p, lengths = [a.to(device) for a in inputs.batch(batch)]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for name, model in models.items():
                out.loc[batch, name] = model(x, od, p, lengths).float().cpu().numpy().astype(float)
        seen += len(batch)
        if (seen // 100 != (seen-len(batch)) // 100) or seen == len(ids):
            print(seen, round(time.monotonic()-start, 2), torch.cuda.max_memory_allocated()/2**30, flush=True)
    if not np.isfinite(out[list(models)].values).all():
        raise ValueError("Invalid score")
    rf.train.save_file(RUN / "scores.csv", lambda path: out.to_csv(path))
    rf.train.dump(RUN / "predict.json", dict(
        checks=checks, outputs=digest(RUN / "scores.csv"), script=digest(__file__),
        torch=str(torch.__version__), device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "cuda", "cpu"])
    args = parser.parse_args()
    os.umask(0o077)
    if args.mode == "prepare":
        prepare()
    else:
        if args.mode == "cuda":
            torch.cuda.set_per_process_memory_fraction(min(1., 2.5 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        predict(torch.device(args.mode))
