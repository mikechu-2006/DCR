"""Matched validation of OD and timing inputs for P4 Dan difficulty."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_dan_eval import target_set  # noqa: E402
from scripts import cnn_context_summary as base, cnn_dan_train as exp  # noqa: E402
from scripts.cnn_input_summary import (  # noqa: E402
    BOOTSTRAPS, BOOTSTRAP_SEED, COMMON, PAIRED, masks_for_od,
)

WITHIN = tuple((a, "base") for a in exp.ARMS if a != "base") + (
    ("od_input", "od_head"), ("od_both", "od_input"), ("od_both", "od_head"),
    ("no_tempo", "no_bpm"), ("no_tempo", "no_phase"),
    ("no_phase", "no_beat"), ("no_phase", "no_bar"),
)
CONTRASTS = tuple((f"p{p}_{a}", f"p{p}_{b}") for p in exp.POWERS for a, b in WITHIN)
VARIANTS = {f"p{p}_{a}": (p, a) for p in exp.POWERS for a in exp.ARMS}


def read_results(root, seeds, datasets, od_table):
    """Require the complete matrix for each requested seed and reproduce both readouts."""
    common = dict(split_sha256=base.digest(base.data.SPLIT), od_sha256=base.digest(od_table),
                  budget=exp.BUDGET, precision="bf16", max_frames=exp.MAX_FRAMES)
    if common["od_sha256"] != exp.OD_DIGEST:
        raise ValueError("Unexpected OD table digest")
    ids = datasets["validation"].ids
    metrics = {name: {k: [] for k in VARIANTS} for name in datasets}
    losses = {name: {k: [] for k in VARIANTS} for name in datasets}
    lengths, runs = None, {}
    for seed in seeds:
        steps, views = base.data.SCHEDULES[seed][0]
        run = runs[seed] = dict(steps=steps, views=views, od_slope={}, scores={}, checkpoints={})
        for key, (power, arm) in VARIANTS.items():
            directory = root / f"p{power}" / str(seed) / arm
            row = json.loads((directory / "result.json").read_text())
            path = directory / "val_scores.csv"
            expected = dict(seed=seed, arm=arm, power=power, scale=exp.SCALES[power], target=exp.TARGET,
                            val_scores_sha256=base.digest(path), checkpoint_sha256=base.digest(directory/"final.pt"))
            for field, value in expected.items():
                if row.get(field) != value:
                    raise ValueError(f"{directory}: missing or incorrect {field}")
            base.check_shared(directory, common, row, COMMON)
            base.check_shared(directory, run, row, PAIRED)
            slope = row["od_slope"]
            if not np.isfinite(slope) or (arm not in ("od_head", "od_both") and slope != 0):
                raise ValueError(f"{directory}: invalid OD slope")
            run["od_slope"][key] = slope
            run["scores"][key] = row["val_scores_sha256"]
            run["checkpoints"][key] = row["checkpoint_sha256"]
            frame = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
            if sorted(frame.index) != ids:
                raise ValueError(f"{path}: expected exactly the P4 validation charts")
            frame = frame.loc[ids]
            n = frame.n_frames.to_numpy()
            if lengths is None:
                if not np.isfinite(n).all() or (n <= 0).any() or (n % 1 != 0).any():
                    raise ValueError(f"{path}: invalid n_frames")
                lengths = n.astype(np.int64)
            if not np.array_equal(n, lengths):
                raise ValueError(f"{path}: mismatched chart lengths")
            values = frame.score.to_dict()
            for name, dataset in datasets.items():
                scores = dataset.evaluate(values)
                for field, value in scores.items():
                    if not np.isclose(value, row[name][field], rtol=1e-6, atol=1e-8):
                        raise ValueError(f"{path}: failed to reproduce {name}/{field}")
                metrics[name][key].append(scores)
                losses[name][key].append(dataset.losses(dataset.vector(values), scores["beta"]))
    return common, runs, lengths, metrics, losses


def intervals(codes, weights, means):
    """Share account draws across all arms and contrasts."""
    sizes = np.bincount(codes, weights=weights)
    totals = np.stack([np.bincount(codes, weights=weights*(means[a]-means[b]))
                       for a, b in CONTRASTS], axis=1)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty((BOOTSTRAPS, len(CONTRASTS)))
    n = len(sizes)
    for start in range(0, BOOTSTRAPS, 128):
        batch = samples[start:start+128]
        draw = rng.integers(n, size=(len(batch), n)) + n*np.arange(len(batch))[:, None]
        counts = np.bincount(draw.ravel(), minlength=len(batch)*n).reshape(-1, n)
        batch[:] = (counts @ totals) / (counts @ sizes)[:, None]
    return np.quantile(samples, [.025, .975], axis=0).T


def group_report(dataset, losses, mask):
    accounts, codes = np.unique(dataset.account[mask], return_inverse=True)
    weights = dataset.weight[mask]
    if not weights.size:
        raise ValueError("No validation pairs in a required group")
    by_seed, means = {}, {}
    for variant, values in losses.items():
        subset = np.asarray(values)[:, mask]
        by_seed[variant] = np.average(subset, weights=weights, axis=1)
        means[variant] = subset.mean(0)
    contrasts = {}
    for (a, b), ci in zip(CONTRASTS, intervals(codes, weights, means), strict=True):
        diff = by_seed[a] - by_seed[b]
        contrasts[f"{a}-{b}"] = dict(mean=float(diff.mean()), by_seed=diff.tolist(), ci_95=ci.tolist())
    return dict(pairs=len(weights), accounts=len(accounts), weight=float(weights.sum()),
                share=float(weights.sum()/dataset.weight.sum()),
                nll={a: float(v.mean()) for a, v in by_seed.items()}, contrasts=contrasts)


def summarize(root, od_table, features, seeds=base.SEEDS):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(base.SEEDS):
        raise ValueError("Expected distinct seeds from 0, 1, 2")
    val = base.validation_set(base.development_rows())
    datasets = dict(dan=target_set(val, exp.TARGET), validation=val)
    common, runs, lengths, metrics, losses = read_results(root, seeds, datasets, od_table)
    nps, families = base.validation_features(val, lengths, features)
    common["val_features_sha256"] = base.digest(features)
    readouts = {}
    for name, dataset in datasets.items():
        masks = {**base.group_masks(dataset, lengths, nps), **masks_for_od(dataset, od_table)}
        groups = {key: group_report(dataset, losses[name], mask) for key, mask in masks.items()}
        means = {key: {field: float(np.mean([v[field] for v in values])) for field in ("nll", "acc_record")}
                 for key, values in metrics[name].items()}
        avg_loss = {key: np.mean(v, axis=0) for key, v in losses[name].items()}
        sensitivity = {f"{a}-{b}": base.family_sensitivity(dataset, avg_loss[a] - avg_loss[b], families)
                       for a, b in CONTRASTS}
        readouts[name] = dict(coverage=dataset.coverage, by_seed=metrics[name], means=means,
                              groups=groups, leave_one_mapset_out=sensitivity)
    return dict(split="val", target=exp.TARGET, scales=exp.SCALES, seeds=list(seeds), arms=list(exp.ARMS),
                common=common, runs=runs, long_if_frames_gt=base.LONG_FRAMES, high_if_nps_gt=base.NPS_CUT,
                primary="dan/overall", readouts=readouts,
                notes=["Dan pairs have exactly one chart reaching the target. Original record weights are retained.",
                       "Record NLL differences are first minus second. All models train and score at square 0.4.",
                       "Each variant and seed fits beta separately on Dan pairs and on all validation pairs.",
                       "Subgroup and leave-one-mapset-out comparisons keep each readout's beta fixed.",
                       "same_od uses exact raw OD equality.",
                       f"Pointwise 95% intervals use {BOOTSTRAPS} paired account resamples after averaging seeds.",
                       "Intervals omit retraining uncertainty and multiple-comparison corrections."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=exp.OUTPUT)
    parser.add_argument("--od-table", type=Path, default=exp.OD_TABLE)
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
        print(name, overall["pairs"], "pairs, record NLL", overall["nll"])
        for contrast, row in overall["contrasts"].items():
            print(contrast, f"{row['mean']:+.6f}", "CI", *row["ci_95"], "seeds", *row["by_seed"])


if __name__ == "__main__":
    main()
