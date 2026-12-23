"""Train SV35 RF models from scratch. Only unlabeled test charts reach this job."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_p4 as p4  # noqa: E402
from scripts import cnn_rf_train as rf, cnn_sv35_stats as moments  # noqa: E402

OUTPUT = moments.OUTPUT
ARMS = ("M", "L", "XL", "H60", "R60")
train = rf.train


class NoSV(rf.ReceptiveCNN):
    """Zero SV before the two paths diverge. Expose OD only after pooling."""

    def __init__(self, arm, seed, stats):
        super().__init__(arm, seed, stats)
        if stats["mean"][17:19] != [0., 0.] or stats["std"][17:19] != [1., 1.]:
            raise ValueError("Raw bypass would introduce nonzero SV features")
        self.od_slope = torch.nn.Parameter(torch.zeros(()))
        with torch.no_grad():
            self.local.conv1.weight[:, 12:].zero_()

    def forward(self, x, od, p, lengths, *, return_details=False, local_features=None):
        clean = x.clone()
        clean[:, 17:19].zero_()
        score, info = super().forward(clean, torch.zeros_like(od), p, lengths,
                                      return_details=True, local_features=local_features)
        info["shift"] = self.od_slope * od.to(score)
        score = score + info["shift"]
        return (score, info) if return_details else score


def make_development_subsets():
    """Optionally derive only train and val from the existing remote parent."""
    charts = p4.chart_table()
    for part in ("train", "val"):
        path = p4.FILES[part]
        if not path.exists():
            rows = pd.read_parquet(p4.history.SPLIT, filters=[("split", "==", part)])
            rows = rows.loc[rows.beatmap_id.isin(charts.index)].reset_index(drop=True)
            if p4.rows_hash(rows) != p4.manifest()["coverage"][part]["rows_sha256"]:
                raise ValueError("Wrong filtered partition")
            path.parent.mkdir(parents=True, exist_ok=True)
            train.save_file(path, lambda tmp: rows.to_parquet(tmp, index=False))
        print(part, len(p4.load_records(part)))


def schedules():
    return tuple(tuple(tuple(p4.manifest()["plans"][str(s)][k]) for k in ("warm", "end"))
                 for s in range(3))


def prepare(seed):
    stats = json.loads(moments.STATS.read_text())
    if not moments.provenance().items() <= stats.items():
        raise ValueError("Invalid training moments")
    table, scaler = p4.chart_table(), stats["scaler"]
    ods = table.loc[table.split.eq("train"), "od"].to_numpy(np.float64)
    if (len(ods) != scaler["charts"] or abs(ods.mean()-scaler["mean"]) > 1e-12
            or abs(ods.std()-scaler["std"]) > 1e-12):
        raise ValueError("Invalid training OD")
    z = ((table.od-scaler["mean"])/scaler["std"]).astype(np.float32).to_dict()
    cache = rf.old.Inputs(p4.ChartCache(), z)
    plan = p4.training_plan(seed)
    for steps, views in schedules()[seed]:
        if sum(len(row[1]) for row in plan[:steps]) != views:
            raise ValueError("Wrong schedule")
    sources = {name: train.digest(ROOT / name) for name in (
        "dcr/cnn_p4.py", "dcr/cnn_history.py", "dcr/cnn_history_train.py", "dcr/cnn_history_data.py",
        "dcr/cnn_history_eval.py", "dcr/cnn_rf.py", "dcr/cnn_rf_attention.py", "scripts/cnn_rf_train.py",
        "scripts/cnn_input_train.py", "scripts/master_table_fixed180.py", "scripts/cnn_sv35_train.py")}
    config = dict(seed=seed, protocol=p4.PROTOCOL, protocol_sha256=stats["protocol_sha256"],
                  stats_sha256=train.digest(moments.STATS), scaler=scaler, sources=sources,
                  cache_sha256=stats["cache_sha256"], schedule_sha256=train.plan_digest(plan),
                  precision="bf16", max_frames=rf.MAX_FRAMES, objective="bt", power=2,
                  scale=rf.SCALE, od_input="head", sv=False, primary="full",
                  init_sha256=rf.old.state_digest(NoSV("S", seed, stats).local))
    return cache, p4.evaluation("val"), p4.evaluation("val", dan=True), plan, stats, config


def initialize(ctx, arm, stage):
    stats, common = ctx[-2:]
    seed = common["seed"]
    joint = stage == "joint"
    if not (joint and arm in ARMS or stage == "warm" and arm in rf.TAILS):
        raise ValueError((arm, stage))
    steps, views = schedules()[seed][int(joint)]
    model = NoSV(arm, seed, stats)
    if rf.old.state_digest(model.local) != common["init_sha256"]:
        raise ValueError("Unpaired model initialization")
    cfg = dict(common, stage=stage, arm=arm, steps=steps, views=views,
               budget=300000 if joint else 100000, field=model.field, active_cnn_channels=12,
               active_raw_channels=18 if arm == "R60" else 0,
               parameters=sum(p.numel() for p in model.parameters()),
               attn_init_sha256=rf.old.state_digest(model.attention) if arm in rf.RADII else None)
    if joint:
        src = arm if arm in rf.TAILS else "S"
        warm, warm_cfg = initialize(ctx, src, "warm")
        state, row = rf.load_checkpoint(OUTPUT / str(seed) / src / "warm", warm_cfg)
        warm.load_state_dict(state)
        model.local.load_state_dict(warm.local.state_dict())
        with torch.no_grad():
            model.od_slope.copy_(warm.od_slope)
        cfg.update(warm_sha256=row["checkpoint_sha256"], warm_loss=row["probes"][-1]["loss"],
                   warm_od_slope=warm.od_slope.item())
    return model, cfg


@torch.inference_mode()
def export_test(ctx, folder, arm, device):
    model, cfg = initialize(ctx, arm, "joint")
    state, row = rf.load_checkpoint(folder, cfg)
    model.load_state_dict(state)
    if model.local.conv1.weight[:, 12:].count_nonzero():
        raise ValueError("Suppressed channel weights changed")
    cache = ctx[0]
    ids = p4.chart_table().query("split == 'test'").index.tolist()
    scores = rf.predict(model.to(device).eval(), cache, ids, device)
    if set(ids) != scores.keys() or not np.isfinite(list(scores.values())).all():
        raise ValueError("Invalid test scores")
    frame = pd.DataFrame([(i, scores[i], cache.frames[i]) for i in ids],
                         columns=["beatmap_id", "score", "n_frames"])
    path = folder / "test_scores.csv"
    train.save_file(path, lambda tmp: frame.to_csv(tmp, index=False))
    meta = dict(seed=cfg["seed"], arm=arm, charts=len(ids), od_slope=model.od_slope.item(),
                test_scores_sha256=train.digest(path), checkpoint_sha256=row["checkpoint_sha256"],
                torch=str(torch.__version__), device=torch.cuda.get_device_name())
    train.dump(folder / "test_meta.json", meta)
    print("Test scores", meta, flush=True)


def run(seed, arm):
    ctx, device = prepare(seed), torch.device("cuda")
    base = OUTPUT / str(seed) / arm
    stages = (["warm"] if arm in rf.TAILS else []) + (["joint"] if arm in ARMS else [])
    # The archived RF loop reads only the warm offset from rf.data. Isolate
    # the new schedule and constructor so archived checkpoint hashes stay valid.
    with (patch.object(rf, "data", SimpleNamespace(SCHEDULES=schedules())),
          patch.object(rf, "initialize", initialize)):
        for stage in stages:
            folder = base / "warm" if stage == "warm" else base
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / "train.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                rf.fit(folder, ctx, arm, stage, device)
                if stage == "joint":
                    export_test(ctx, folder, arm, device)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--seed", type=int, choices=range(3))
    parser.add_argument("--arm", choices=("S", *ARMS))
    args = parser.parse_args()
    if args.prepare:
        make_development_subsets()
    elif args.seed is None or args.arm is None:
        parser.error("Supply --seed and --arm")
    else:
        torch.cuda.set_per_process_memory_fraction(
            min(1., 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        run(args.seed, args.arm)
