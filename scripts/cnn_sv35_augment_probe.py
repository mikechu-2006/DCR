"""Re-score clean training charts from the frozen SV35 M/H60 augmentation study.

Run once per seed, on a single GPU with the original events.npz. Does not
create model files, update parameters, change the input cache or read test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd()) if __file__ == "<stdin>" else str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_equiv_train as exp, master_table_fixed180 as bt


def loss(z, target, weight):
    return float(np.average(np.logaddexp(0., z) - target*z, weights=weight))


def sample_loss(plan, scores):
    pieces = []
    for ids, a, b, target, weight in plan:
        d = np.asarray([scores[i] for i in ids], dtype=np.float64)
        pieces.append((d[b] - d[a], target, weight))
    return loss(*(np.concatenate(values) for values in zip(*pieces, strict=True)))


@torch.inference_mode()
def evaluate(seed, archive, arms):
    inputs, _, _, plan, stats, info = exp.prepare("MC", seed, archive)
    split = exp.p4.load_records("train")
    ids = sorted(map(int, split.beatmap_id.unique()))
    table = bt.pairs(split, {k: i for i, k in enumerate(ids)})
    weight = bt.weights("record", table["pn"], table["n_players"])
    if len(weight) != exp.p4.manifest()["coverage"]["train"]["pairs"]:
        raise ValueError("Incorrect training population")
    cut = exp.base.schedules()[seed][0][0]
    for code in arms:
        for stage in ("warm", "joint"):
            warm = stage == "warm"
            arm = "M" if code.startswith("M") else "S" if warm else "H60"
            aug = code in ("HA", "MA")
            if aug:
                path = exp.OUTPUT / code / str(seed) / stage
            else:
                path = exp.base.OUTPUT / str(seed) / arm
                if warm:
                    path /= "warm"
            row = exp.job.read(path / "result.json")
            sha = exp.train.digest(path / "final.pt")
            cfg = row["config"] if aug else row
            if sha != (row["files"]["final.pt"] if aug else row["checkpoint_sha256"]):
                raise ValueError("Mismatched checkpoint")
            if (cfg["arm"] != arm or cfg["stage"] != stage or cfg["seed"] != seed
                    or cfg["protocol"] != exp.p4.PROTOCOL or cfg["sv"]
                    or cfg["schedule" if aug else "schedule_sha256"] != info["schedule"]
                    or cfg["stats" if aug else "stats_sha256"] != info["stats"]
                    or (aug and (cfg["code"] != code or not cfg["jitter"] or not cfg["random_mirror"]))):
                raise ValueError("Different training plan or model")
            ck = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
            if any(cfg[k] != v for k, v in ck["config"].items()):
                raise ValueError("Config mismatch")
            net = exp.base.NoSV(arm, seed, stats)
            net.load_state_dict(ck["model"])
            if net.local.conv1.weight[:, 12:].count_nonzero():
                raise ValueError("Unexpected channels")
            net.to(exp.job.DEVICE).eval()
            scores = exp.job.rf.predict(net, inputs, ids, exp.job.DEVICE)
            d = np.asarray([scores[i] for i in ids], dtype=np.float64)
            if not np.isfinite(d).all() or len(scores) != len(ids):
                raise ValueError("Incomplete scores")
            z = d[table["ib"]] - d[table["ia"]]
            active = plan[:cut] if warm else plan
            result = dict(code=code, seed=seed, stage=stage, sha=sha,
                          pairs=len(weight), views=sum(len(b[1]) for b in active),
                          train=loss(z, table["y"], weight), seen=sample_loss(active, scores),
                          first256=sample_loss(plan[:256], scores))
            print(json.dumps(result, allow_nan=False), flush=True)
            del net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--archive", type=Path, default=Path("events.npz"))
    parser.add_argument("--arms", nargs="+", default=["HA", "MA", "H60", "M"],
                        choices=["HA", "MA", "H60", "M"])
    args = parser.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1., 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    evaluate(args.seed, args.archive, args.arms)
