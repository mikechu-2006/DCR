"""Readout-only OD on the P4 S CNN. Fit the scalar and all CNN layers jointly."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_summary as report, cnn_rf_train as rf  # noqa: E402

OUTPUT = rf.OUTPUT / "od_head"


class ODHead(rf.ReceptiveCNN):
    """Keep the S convolution shape. Only the post-pooling term receives OD."""

    def __init__(self, arm, seed, stats=None):
        if arm != "S":
            raise ValueError("OD readout control requires S")
        super().__init__(arm, seed, stats)
        self.od_slope = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, od, p, lengths, *, return_details=False, **kwargs):
        score, info = super().forward(x, torch.zeros_like(od), p, lengths, return_details=True, **kwargs)
        shift = self.od_slope * od.to(device=score.device, dtype=score.dtype)
        return (score + shift, dict(info, shift=shift)) if return_details else score + shift


def head_config(reference):
    return dict(reference, od_input="head", head_sha256=rf.train.digest(__file__),
                parameters=reference["parameters"] + 1)


def check_head(path, reference):
    state, row = rf.load_checkpoint(path, head_config(reference))
    slope = state["od_slope"].item()
    if (not math.isfinite(slope) or row.get("od_slope", slope) != slope
            or state["local.conv1.weight"][:, 14].count_nonzero()):
        raise ValueError("Invalid OD readout or nonzero OD convolution weights")
    return dict(row, od_slope=slope)


def fit_head(ctx, device, folder):
    _, ref = rf.initialize(ctx, "S", "warm")
    local_ctx = (*ctx[:-1], dict(ctx[-1], od_input="head", head_sha256=rf.train.digest(__file__)))
    folder.mkdir(parents=True, exist_ok=True)
    # rf.fit constructs its own model. Scope the constructor change to this single CLI process.
    with (folder / "train.lock").open("a") as lock, patch.object(rf, "ReceptiveCNN", ODHead):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rf.fit(folder, local_ctx, "S", "warm", device)
        row = check_head(folder, ref)
        rf.train.dump(folder / "result.json", row)
    print("OD slope", row["od_slope"], flush=True)
    return row


def run(seed):
    device = torch.device("cuda")
    ctx = rf.prepare(seed, device)
    _, ref = rf.initialize(ctx, "S", "warm")
    rf.load_checkpoint(rf.OUTPUT / str(seed) / "S" / "warm", ref)
    fit_head(ctx, device, OUTPUT / str(seed))


def contrast(ds, values, mask):
    accounts, codes = np.unique(ds.account[mask], return_inverse=True)
    sample = SimpleNamespace(account=codes, weight=ds.weight[mask])
    row = report.base.paired_contrast(sample, values[:, mask], np.zeros(mask.sum(), dtype=bool))
    return dict(pairs=int(mask.sum()), accounts=len(accounts),
                **{k: row[k] for k in ("by_seed", "mean", "ci_95")})


def summarize():
    base = report.base
    val = base.validation_set(rf.development_rows())
    sets = dict(dan=rf.target_set(val, rf.TARGET), validation=val)
    archived = report.old.OUTPUT / "p2"
    use_old = all((archived / str(s) / "no_tempo" / "result.json").is_file() for s in base.SEEDS)
    labels = ["S", "zero_od", "head"] + (["no_tempo"] if use_old else [])
    metrics = {k: {a: [] for a in labels} for k in sets}
    losses = {k: {a: [] for a in labels} for k in sets}
    direct = {k: [] for k in sets}
    odds = pd.read_csv(rf.old.OD_TABLE, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    common = dict(split_sha256=base.digest(rf.data.SPLIT), od_sha256=base.digest(rf.old.OD_TABLE))
    if common["od_sha256"] != rf.old.OD_DIGEST:
        raise ValueError("Unknown P4 OD table")
    lengths, slopes, curves = None, {}, {}
    for seed in base.SEEDS:
        roots = dict(S=rf.OUTPUT / str(seed) / "S" / "warm",
                     zero_od=rf.OUTPUT / "od_control" / str(seed), head=OUTPUT / str(seed),
                     no_tempo=archived / str(seed) / "no_tempo")
        ref = json.loads((roots["S"] / "config.json").read_text())
        rf.load_checkpoint(roots["S"], ref)
        curves[seed] = {}
        for label in labels:
            path = roots[label]
            if label == "head":
                row = check_head(path, ref)
                slopes[seed] = row["od_slope"]
            else:
                row = report.load_row(path, seed, "no_tempo" if label == "no_tempo" else "S", "warm")
            if label == "zero_od":
                cfg = dict(ref, od_input="zero", control_sha256=row["control_sha256"])
                state, _ = rf.load_checkpoint(path, cfg)
                if state["local.conv1.weight"][:, 14].count_nonzero():
                    raise ValueError("OD plane in zero control was trainable")
            base.check_shared(path, common, row, ("split_sha256", "cache_sha256", "od_sha256", "scaler"))
            if label != "no_tempo":
                base.check_shared(path, common, row, ("train_sha256", "model_sha256", "max_frames", "sources"))
                curve = report.probe_curve(path, row)
                curves[seed][label] = curve
                if (curve[0] != curves[seed]["S"][0] or [(i["views"], i["step"]) for i in curve] !=
                        [(i["views"], i["step"]) for i in curves[seed]["S"]]):
                    raise ValueError("Unmatched training probes")
            lengths = report.read_scores(path, dict(row, arm=label), sets, lengths, metrics, losses)
        # Fixed trained CNN, fixed beta, with and without the explicit OD adjustment.
        frame = pd.read_csv(roots["head"] / "val_scores.csv", float_precision="round_trip")
        d = val.vector(frame.set_index("beatmap_id").score.to_dict())
        z = ((odds.loc[val.ids, "od"] - ref["scaler"]["mean"]) / ref["scaler"]["std"]).to_numpy(np.float32)
        stripped = d - np.float32(slopes[seed]) * z
        for key, ds in sets.items():
            beta = metrics[key]["head"][-1]["beta"]
            direct[key].append(losses[key]["head"][-1] - ds.losses(stripped, beta))
    nps, families = base.validation_features(val, lengths, rf.data.RUN_DIR / "val_features.csv")
    readouts = {}
    for name, ds in sets.items():
        masks = {**base.group_masks(ds, lengths, nps), **report.masks_for_od(ds, rf.old.OD_TABLE)}
        deltas = {f"head-{a}": np.subtract(losses[name]["head"], losses[name][a])
                  for a in labels if a != "head"}
        deltas["head-stripped"] = np.stack(direct[name])
        if np.max(np.abs(deltas["head-stripped"][:, masks["same_od"]])) > 1e-12:
            raise ValueError("Common OD shift did not cancel")
        groups = {g: {k: contrast(ds, v, m) for k, v in deltas.items()} for g, m in masks.items()}
        sensitivity = {k: base.family_sensitivity(ds, v.mean(0), families) for k, v in deltas.items()}
        means = {a: {f: float(np.mean([row[f] for row in rows])) for f in ("nll", "acc_record")}
                 for a, rows in metrics[name].items()}
        readouts[name] = dict(means=means, by_seed=metrics[name], groups=groups, leave_one_mapset_out=sensitivity)
        print(name, means, groups["overall"])
    result = dict(split="val", target=rf.TARGET, scale=rf.SCALE, od_slope=slopes, probes=curves,
                  notes=["S uses input OD. Zero and head use a zero 15th plane.",
                         "head-stripped removes only the linear shift at fixed weights and beta.",
                         "All other differences compare retrained arms with separately calibrated beta."],
                  readouts=readouts)
    base.dump(OUTPUT / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=(0, 1, 2))
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize()
    else:
        run(args.seed)
