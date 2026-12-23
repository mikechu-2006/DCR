"""Post-hoc 100k control with the same 15-slot CNN, setting the standardized OD plane to zero."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_train as rf, cnn_rf_summary as report  # noqa: E402

OUTPUT = rf.OUTPUT / "od_control"


def run(seed):
    device = torch.device("cuda")
    ctx = rf.prepare(seed, device)
    _, cfg = rf.initialize(ctx, "S", "warm")
    rf.load_checkpoint(rf.OUTPUT / str(seed) / "S" / "warm", cfg)
    ctx[0].od = dict.fromkeys(ctx[0].od, 0.)
    ctx[-1].update(od_input="zero", control_sha256=rf.train.digest(__file__))
    folder = OUTPUT / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rf.fit(folder, ctx, "S", "warm", device)


def summarize():
    base = report.base
    val = base.validation_set(rf.development_rows())
    sets = dict(dan=rf.target_set(val, rf.TARGET), validation=val)
    labels = ("S", "zero_od")
    metrics = {name: {a: [] for a in labels} for name in sets}
    losses = {name: {a: [] for a in labels} for name in sets}
    lengths, curves = None, {}
    for seed in base.SEEDS:
        curves[seed] = {}
        for label, path in zip(labels, (rf.OUTPUT / str(seed) / "S" / "warm", OUTPUT / str(seed)), strict=True):
            row = report.load_row(path, seed, "S", "warm")
            weights = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
            cfg = weights["config"]
            if any(row[k] != v for k, v in cfg.items()):
                raise ValueError(f"Checkpoint mismatch in {path}")
            if label == "S":
                reference = cfg
            else:
                expected = dict(reference, od_input="zero", control_sha256=rf.train.digest(__file__))
                if cfg != expected or weights["model"]["local.conv1.weight"][:, 14].count_nonzero():
                    raise ValueError("Expected matching 15-channel control with OD disabled")
            curves[seed][label] = report.probe_curve(path, row)
            lengths = report.read_scores(path, dict(row, arm=label), sets, lengths, metrics, losses)
        a, b = curves[seed].values()
        if (a[0] != b[0] or [(i["views"], i["step"]) for i in a] != [(i["views"], i["step"]) for i in b]):
            raise ValueError("Unexpected differences in starting probe or training schedule")
    nps, families = base.validation_features(val, lengths, rf.data.RUN_DIR / "val_features.csv")
    readouts = {}
    for name, ds in sets.items():
        masks = {**base.group_masks(ds, lengths, nps), **report.masks_for_od(ds, rf.old.OD_TABLE)}
        delta = np.subtract(losses[name]["S"], losses[name]["zero_od"])
        groups = {}
        for key, mask in masks.items():
            accounts, codes = np.unique(ds.account[mask], return_inverse=True)
            subset = SimpleNamespace(account=codes, weight=ds.weight[mask])
            row = base.paired_contrast(subset, delta[:, mask], np.zeros(mask.sum(), dtype=bool))
            groups[key] = dict(pairs=int(mask.sum()), accounts=len(accounts),
                               **{k: row[k] for k in ("by_seed", "mean", "ci_95")})
        means = {a: float(np.mean([m["nll"] for m in rows])) for a, rows in metrics[name].items()}
        readouts[name] = dict(means=means, by_seed=metrics[name], groups=groups,
                              leave_one_mapset_out=base.family_sensitivity(ds, delta.mean(0), families))
        print(name, means, groups["overall"])
    base.dump(OUTPUT / "summary.json", dict(split="val", contrast="S minus zero_od", probes=curves,
                                           target=rf.TARGET, scale=rf.SCALE, readouts=readouts))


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
