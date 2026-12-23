"""Paired P4 validation for the CNN channel and OD retraining experiments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_summary as base, cnn_input_train as exp  # noqa: E402

COMMON = ("split_sha256", "cache_sha256", "od_sha256", "train_sha256", "model_sha256",
          "precision", "max_frames", "budget", "sources", "scaler")
PAIRED = ("init_sha256", "schedule_sha256", "steps", "views")
CONTRASTS = tuple((a, "full") for a in exp.ARMS if a != "full") + (
    ("no_scroll_kiai", "no_kiai"), ("no_scroll_kiai", "no_scroll"),
    ("no_scroll", "no_sv"), ("no_scroll", "no_sv_change"),
    ("od_input", "od_head"), ("od_both", "od_input"), ("od_both", "od_head"),
)
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 20261201


def read_results(root, seeds, val, od_table):
    """Require all arms and recover paired per-comparison losses from chart scores."""
    common = dict(split_sha256=base.digest(base.data.SPLIT), od_sha256=base.digest(od_table),
                  budget=exp.BUDGET, precision="bf16", max_frames=exp.MAX_FRAMES)
    provenance = {}
    metrics = {name: {a: [] for a in exp.ARMS} for name in base.READOUTS}
    losses = {name: {a: [] for a in exp.ARMS} for name in base.READOUTS}
    lengths = None
    for seed in seeds:
        steps, views = base.data.SCHEDULES[seed][0]
        run = provenance[seed] = dict(scores={}, steps=steps, views=views, od_slope={})
        for arm in exp.ARMS:
            directory = root / str(seed) / arm
            row = json.loads((directory / "result.json").read_text())
            path = directory / "val_scores.csv"
            if (row["seed"], row["arm"]) != (seed, arm) or row["val_scores_sha256"] != base.digest(path):
                raise ValueError(f"{directory}: invalid seed, arm or score file digest")
            base.check_shared(directory, common, row, COMMON)
            base.check_shared(directory, run, row, PAIRED)
            slope = row["od_slope"]
            if not np.isfinite(slope) or (arm not in ("od_head", "od_both") and slope != 0):
                raise ValueError(f"{directory}: invalid OD slope")
            run["od_slope"][arm] = slope
            run["scores"][arm] = row["val_scores_sha256"]
            frame = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
            if sorted(frame.index) != val.ids:
                raise ValueError(f"{path}: expected exactly the validation charts")
            frame = frame.loc[val.ids]
            n = frame.n_frames.to_numpy()
            if lengths is None:
                if not np.isfinite(n).all() or (n <= 0).any() or (n % 1 != 0).any():
                    raise ValueError(f"{path}: invalid n_frames")
                lengths = n.astype(np.int64)
            if not np.array_equal(n, lengths):
                raise ValueError(f"{path}: mismatched chart lengths")
            for name, field in base.READOUTS.items():
                values = frame[name].to_dict()
                scores = val.evaluate(values)
                for key, v in scores.items():
                    np.testing.assert_allclose(v, row[field][key], rtol=1e-6, atol=1e-8,
                                               err_msg=f"{path}: mismatched {field}/{key}")
                metrics[name][arm].append(scores)
                losses[name][arm].append(val.losses(val.vector(values), scores["beta"]))
    return common, provenance, lengths, metrics, losses


def masks_for_od(val, od_table):
    table = pd.read_csv(od_table, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    table = table.loc[table.split == "val"].sort_index()
    checksums = pd.read_csv(base.data.MANIFEST).set_index("beatmap_id", verify_integrity=True).checksum
    if (list(table.index) != val.ids or not table.checksum.equals(checksums.loc[val.ids])
            or not np.isfinite(table.od).all()):
        raise ValueError("OD table does not match the pinned validation charts")
    od = table.od.to_numpy()
    same = od[val.ia] == od[val.ib]
    return {"same_od": same, "different_od": ~same}


def paired_intervals(codes, weights, means):
    """Match cnn_history_eval.paired_contrast, sharing draws across all contrasts."""
    sizes = np.bincount(codes, weights=weights)
    totals = np.stack([np.bincount(codes, weights=weights*(means[a] - means[b]))
                       for a, b in CONTRASTS], axis=1)
    n = len(sizes)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty((BOOTSTRAPS, len(CONTRASTS)))
    for start in range(0, BOOTSTRAPS, 128):
        batch = samples[start:start+128]
        # Each row is one bootstrap replicate of whole participating accounts.
        draw = rng.integers(n, size=(len(batch), n)) + n*np.arange(len(batch))[:, None]
        count = np.bincount(draw.ravel(), minlength=len(batch)*n).reshape(-1, n)
        batch[:] = (count @ totals) / (count @ sizes)[:, None]
    return np.quantile(samples, [.025, .975], axis=0).T


def group_report(val, losses, mask):
    accounts, codes = np.unique(val.account[mask], return_inverse=True)
    w = val.weight[mask]
    if not w.size:
        raise ValueError("No validation pairs in a required group")
    by_seed, means = {}, {}
    for arm, values in losses.items():
        subset = np.asarray(values)[:, mask]
        by_seed[arm] = np.average(subset, weights=w, axis=1)
        means[arm] = subset.mean(0)
    intervals = paired_intervals(codes, w, means)
    contrasts = {}
    for (a, b), interval in zip(CONTRASTS, intervals):
        delta = by_seed[a] - by_seed[b]
        contrasts[f"{a}-{b}"] = dict(mean=float(delta.mean()), by_seed=delta.tolist(),
                                     ci_95=interval.tolist())
    return dict(pairs=len(w), accounts=len(accounts), weight=float(w.sum()), share=float(w.sum()/val.weight.sum()),
                nll={a: float(v.mean()) for a, v in by_seed.items()}, contrasts=contrasts)


def summarize(root, od_table, features, seeds=base.SEEDS):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(base.SEEDS):
        raise ValueError("Expected distinct seeds from 0, 1, 2")
    val = base.validation_set(base.development_rows())
    common, runs, lengths, metrics, losses = read_results(root, seeds, val, od_table)
    nps, families = base.validation_features(val, lengths, features)
    common["val_features_sha256"] = base.digest(features)
    masks = {**base.group_masks(val, lengths, nps), **masks_for_od(val, od_table)}
    readouts = {}
    for name, values in losses.items():
        groups = {key: group_report(val, values, mask) for key, mask in masks.items()}
        sensitivity = {
            f"{a}-{b}": base.family_sensitivity(val, np.subtract(values[a], values[b]).mean(0), families)
            for a, b in CONTRASTS
        }
        readouts[name] = dict(by_seed=metrics[name], groups=groups, leave_one_mapset_out=sensitivity)
    return dict(split="val", coverage=val.coverage, seeds=list(seeds), arms=list(exp.ARMS),
                common=common, runs=runs, long_if_frames_gt=base.LONG_FRAMES, high_if_nps_gt=base.NPS_CUT,
                primary="score/overall", readouts=readouts,
                notes=["Record NLL differences are first minus second. Positive no_* minus full favors retention.",
                       "Each arm, seed and readout fits beta on full validation. Group weights and beta stay fixed.",
                       "same_od uses exact raw OD equality. score_p02 is a secondary readout.",
                       "Pointwise 95% intervals use 2000 paired account resamples after averaging seeds.",
                       "Intervals omit retraining uncertainty and multiple-comparison corrections."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=base.data.RUN_DIR / "input_ablation")
    parser.add_argument("--od-table", type=Path, default=base.data.RUN_DIR / "input_od.csv")
    parser.add_argument("--val-features", type=Path, default=base.data.RUN_DIR / "val_features.csv")
    parser.add_argument("--seeds", type=int, choices=base.SEEDS, nargs="+", default=list(base.SEEDS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.run_dir, args.od_table, args.val_features, args.seeds)
    suffix = "" if args.seeds == list(base.SEEDS) else "_seeds_" + "_".join(map(str, args.seeds))
    path = args.output or args.run_dir / f"summary{suffix}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    base.dump(path, result)
    print(path)
    for name, readout in result["readouts"].items():
        overall = readout["groups"]["overall"]
        print(name, "record NLL", overall["nll"])
        for contrast, row in overall["contrasts"].items():
            print(contrast, f"{row['mean']:+.6f}", "CI", *row["ci_95"], "seeds", *row["by_seed"])


if __name__ == "__main__":
    main()
