"""Paired validation of linear and spline OD heads on the same frozen CNN."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_od_head as head, cnn_rf_summary as report  # noqa: E402

base = report.base
OUTPUT = head.OUTPUT.parent / "od_local"
ARMS = ("A", "B", "C", "D", "E")
LABELS = ("od_head", *ARMS)
PAIRS = (("B", "A"), ("C", "B"), ("C", "A"), ("D", "A"), ("E", "C"), ("E", "D"),
         ("E", "A")) + tuple((a, "od_head") for a in ARMS)
INTERACTION = "(E-D)-(C-A)"
COMMON = ("split_sha256", "od_sha256", "cache_sha256", "scaler")


def load_run(path, seed, label, common, paired):
    row = json.loads((path / "result.json").read_text())
    expected = dict(seed=seed, arm=label, checkpoint_sha256=base.digest(path / "final.pt"),
                    val_scores_sha256=base.digest(path / "val_scores.csv"))
    if label == "od_head":
        steps, views = base.data.SCHEDULES[seed][0]
        expected.update(arm="S", od_input="head", target=.965, scale=.4, power=2, steps=steps, views=views)
    else:
        expected["source_sha256"] = paired["source_sha256"]
        base.check_shared(path, paired, row, ("schedule_sha256", "views", "steps"))
        if row["views"] < 1 or row["steps"] < 1:
            raise ValueError(f"{path}: incomplete continuation")
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{path}: missing or unmatched {key}")
    base.check_shared(path, common, row, COMMON)
    alpha = row["od_slope" if label == "od_head" else "alpha"]
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError(f"{path}: invalid alpha")
    return dict(row, arm=label, alpha=alpha)


def differences(losses):
    result = {f"{a}-{b}": np.subtract(losses[a], losses[b]) for a, b in PAIRS}
    result[INTERACTION] = result["E-D"] - result["C-A"]
    return result


def summarize():
    val = base.validation_set(base.development_rows())
    sets = dict(dan=report.target_set(val, .965), validation=val)
    od_table = head.rf.old.OD_TABLE
    common = dict(split_sha256=base.digest(base.data.SPLIT), od_sha256=base.digest(od_table))
    if common["od_sha256"] != head.rf.old.OD_DIGEST:
        raise ValueError("Unknown P4 OD table")
    metrics = {k: {a: [] for a in LABELS} for k in sets}
    losses = {k: {a: [] for a in LABELS} for k in sets}
    score_vectors = {a: [] for a in LABELS}
    runs, lengths = {}, None
    for seed in base.SEEDS:
        paired = runs[seed] = dict(alpha={}, checkpoints={}, scores={})
        for label in LABELS:
            path = head.OUTPUT / str(seed) if label == "od_head" else OUTPUT / str(seed) / label
            row = load_run(path, seed, label, common, paired)
            if label == "od_head":
                paired["source_sha256"] = row["checkpoint_sha256"]
            paired["alpha"][label] = row["alpha"]
            paired["checkpoints"][label] = row["checkpoint_sha256"]
            paired["scores"][label] = row["val_scores_sha256"]
            lengths = report.read_scores(path, row, sets, lengths, metrics, losses)
            table = pd.read_csv(path / "val_scores.csv", float_precision="round_trip", index_col="beatmap_id")
            score_vectors[label].append(val.vector(table.score.to_dict()))
    features = base.data.RUN_DIR / "val_features.csv"
    nps, families = base.validation_features(val, lengths, features)
    common["val_features_sha256"] = base.digest(features)
    readouts = {}
    for name, ds in sets.items():
        masks = {**base.group_masks(ds, lengths, nps), **report.masks_for_od(ds, od_table)}
        delta = differences(losses[name])
        groups = {g: {k: head.contrast(ds, v, m) for k, v in delta.items()} for g, m in masks.items()}
        sensitivity = {k: base.family_sensitivity(ds, v.mean(0), families) for k, v in delta.items()}
        # Separately calibrated beta can change NLL even when a shared OD shift cancels on both endpoints.
        at_a_scale = {a: [ds.losses(v, ref["beta"]) for v, ref in
                          zip(values, metrics[name]["A"], strict=True)] for a, values in score_vectors.items()}
        fixed = {k: head.contrast(ds, d, masks["same_od"]) for k, d in differences(at_a_scale).items()}
        means = {a: {key: float(np.mean([r[key] for r in rows])) for key in ("nll", "acc_record")}
                 for a, rows in metrics[name].items()}
        readouts[name] = dict(coverage=ds.coverage, means=means, by_seed=metrics[name], groups=groups,
                              leave_one_mapset_out=sensitivity, same_od_fixed_A_beta=fixed)
    return dict(split="val", target=.965, scale=.4, seeds=list(base.SEEDS), common=common, runs=runs,
                notes=["A through E are paired frozen continuations. od_head is the original trained model.",
                       "D and E use four spline slopes. Their alpha is the arithmetic mean of these slopes.",
                       "Negative (E-D)-(C-A) favors local conditioning more with the spline than without it.",
                       "Negative NLL differences favor the first arm. Beta is fitted per seed, arm and readout.",
                       "Group and leave-one-mapset-out scores retain the original beta and pair weights.",
                       "Account intervals condition on the trained seeds and fitted scales."],
                readouts=readouts)


if __name__ == "__main__":
    result = summarize()
    base.dump(OUTPUT / "summary.json", result)
    for name, readout in result["readouts"].items():
        print(name, readout["means"], readout["groups"]["overall"])
