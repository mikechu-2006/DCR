"""Post-hoc P4 validation checks on archived square 0.4 predictions, with beta fixed."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cnn_dan_summary import base, exp, read_results, target_set  # noqa: E402

# These two mapsets were identified in the earlier 24-point readout sweep.
PRIOR_SETS = (623951, 1997707)
CONTRASTS = (("no_tempo", "base"), ("no_phase", "base"), ("no_bpm", "base"),
             ("no_tempo", "no_phase"), ("no_tempo", "no_bpm"),
             ("od_input", "base"), ("od_input", "od_head"), ("od_head", "base"))


def summarize_diff(dataset, delta, mask):
    w = dataset.weight[mask]
    by_seed = np.average(np.array(delta)[:, mask], axis=1, weights=w)
    return dict(mean=float(by_seed.mean()), by_seed=by_seed.tolist(),
                share=float(w.sum()/dataset.weight.sum()), pairs=len(w))


def head_contribution(dataset, metrics, losses, root, z, arm):
    """Subtract the explicit FP32 term from archived predictions, retaining the trained CNN."""
    difference = []
    for seed in base.SEEDS:
        directory = root / "p2" / str(seed) / arm
        row = json.loads((directory / "result.json").read_text())
        scores = pd.read_csv(directory / "val_scores.csv", float_precision="round_trip")
        d = dataset.vector(scores.set_index("beatmap_id").score.to_dict())
        shift = np.float32(row["od_slope"]) * z
        beta = metrics["p2_" + arm][seed]["beta"]
        difference.append(losses["p2_" + arm][seed] - dataset.losses(d - shift, beta))
    same = z[dataset.ia] == z[dataset.ib]
    if np.max(np.abs(np.array(difference)[:, same])) > 1e-12:
        raise ValueError("A common OD shift should cancel for equal-OD pairs")
    return {name: summarize_diff(dataset, difference, mask) for name, mask in
            (("overall", np.ones_like(same)), ("same_od", same), ("different_od", ~same))}


def main():
    root = exp.OUTPUT
    val = base.validation_set(base.development_rows())
    datasets = dict(dan=target_set(val, exp.TARGET), validation=val)
    common, _, lengths, metrics, losses = read_results(root, base.SEEDS, datasets, exp.OD_TABLE)
    nps, families = base.validation_features(val, lengths, base.data.RUN_DIR / "val_features.csv")
    scaler = common["scaler"]
    od = pd.read_csv(exp.OD_TABLE, float_precision="round_trip").set_index("beatmap_id").loc[val.ids, "od"]
    z = ((od - scaler["mean"]) / scaler["std"]).to_numpy(dtype=np.float32)
    excluded = np.isin(families, PRIOR_SETS)
    out = dict(excluded_mapsets=PRIOR_SETS, split="val", target=exp.TARGET, fixed_beta=True,
               head_effect="original minus predictions with alpha*z removed, without retraining",
               contrasts="first minus second, fixed record weights", readouts={})
    for name, ds in datasets.items():
        keep = ~(excluded[ds.ia] | excluded[ds.ib])
        high = base.group_masks(ds, lengths, nps)["both_long_high"]
        diffs = {"no_prior_sets": keep, "both_long_high": high, "other_pairs": ~high}
        groups = {}
        for key, mask in diffs.items():
            groups[key] = {f"{a}-{b}": summarize_diff(
                ds, np.subtract(losses[name]["p2_"+a], losses[name]["p2_"+b]), mask) for a, b in CONTRASTS}
        head = {arm: head_contribution(ds, metrics[name], losses[name], root, z, arm)
                for arm in ("od_head", "od_both")}
        out["readouts"][name] = dict(groups=groups, head=head)
        for group, rows in groups.items():
            print(name, group, rows["no_tempo-base"]["pairs"], rows["no_tempo-base"]["share"],
                  {a: round(v["mean"], 6) for a, v in rows.items()})
        print(name, "head effects", {a: row["overall"] for a, row in head.items()})
    base.dump(root / "diagnostics.json", out)


if __name__ == "__main__":
    main()
