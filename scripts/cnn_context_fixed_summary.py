"""Matched fixed-query P4 validation with a fresh score of the original G checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_summary as base  # noqa: E402

ARMS = ("A", "G0", "G16", "G60")
PRIMARY = (("G60", "G0"), ("G60", "G16"))
CONTRASTS = PRIMARY + (("G16", "G0"), ("G0", "A"), ("G60", "A"))
COMMON = base.COMMON + ("precision", "max_frames")


def read_results(root, reference, seeds, val, split_hash):
    """Check identities and scores against each seed's archived G before pairing."""
    common = dict(split_sha256=split_hash, warm_budget=100000, budget=50000)
    runs = {}
    metrics = {name: {a: [] for a in ARMS} for name in base.READOUTS}
    losses = {name: {a: [] for a in ARMS} for name in base.READOUTS}
    lengths = None
    for seed in seeds:
        matched = runs[seed] = {"scores": {}, "reference": {}}
        for arm in ("G", *ARMS):
            folder = (reference if arm == "G" else root) / str(seed) / arm
            row = json.loads((folder / "result.json").read_text())
            path = folder / "val_scores.csv"
            if (row["seed"], row["arm"]) != (seed, arm) or row["val_scores_sha256"] != base.digest(path):
                raise ValueError(f"{folder}: invalid seed, arm or score file digest")
            base.check_shared(folder, common, row, COMMON)
            base.check_shared(folder, matched, row, base.WARM)
            if arm == "A":
                if row["steps"] or row["views"] or row["init_sha256"] is not None:
                    raise ValueError(f"{folder}: expected the warm A endpoint")
            else:
                base.check_shared(folder, matched, row, base.CONTEXT)
            if arm == "G":
                matched["reference_checkpoint_sha256"] = row["checkpoint_sha256"]
                weights = folder / "final.pt"
                if weights.is_file() and base.digest(weights) != row["checkpoint_sha256"]:
                    raise ValueError(f"{folder}: archived checkpoint digest mismatch")
            else:
                base.check_shared(folder, common, row, ("fixed_train_sha256",))
                base.check_shared(folder, matched, row, ("reference_checkpoint_sha256",))
                if arm == "G60" and row["checkpoint_sha256"] != matched["reference_checkpoint_sha256"]:
                    raise ValueError(f"{folder}: G60 must reuse the archived G checkpoint")
            matched["scores"][arm] = row["val_scores_sha256"]
            frame = pd.read_csv(path).set_index("beatmap_id", verify_integrity=True)
            if sorted(frame.index) != val.ids:
                raise ValueError(f"{path}: expected exactly the P4 validation charts")
            frame = frame.loc[val.ids]
            n = frame.n_frames.to_numpy()
            if lengths is None:
                if not np.isfinite(n).all() or (n <= 0).any() or (n % 1 != 0).any():
                    raise ValueError(f"{path}: invalid n_frames")
                lengths = n.astype(np.int64)
            if not np.array_equal(n, lengths):
                raise ValueError(f"{path}: mismatched chart lengths")
            if arm == "G":
                original = frame
            for name, field in base.READOUTS.items():
                values = frame[name].to_dict()
                scores = val.evaluate(values)
                for key, value in scores.items():
                    np.testing.assert_allclose(value, row[field][key], rtol=1e-6, atol=1e-8,
                                               err_msg=f"{path}: mismatched {field}/{key}")
                if arm == "G":
                    matched["reference"][name] = {"original": scores}
                    continue
                if arm == "G60":
                    ref = matched["reference"][name]
                    ref["max_abs_score_change"] = float((frame[name] - original[name]).abs().max())
                    ref["delta"] = {k: v - ref["original"][k] for k, v in scores.items()}
                metrics[name][arm].append(scores)
                losses[name][arm].append(val.losses(val.vector(values), scores["beta"]))
    return common, runs, lengths, metrics, losses


def group_report(val, losses, mask):
    accounts, codes = np.unique(val.account[mask], return_inverse=True)
    weight = val.weight[mask]
    if not weight.size:
        raise ValueError("No validation pairs in a required group")
    subset = SimpleNamespace(account=codes, weight=weight)
    selected = {a: np.asarray(rows)[:, mask] for a, rows in losses.items()}
    nll = {a: float(np.average(rows.mean(0), weights=weight)) for a, rows in selected.items()}
    contrasts = {}
    for a, b in CONTRASTS:
        paired = base.paired_contrast(subset, selected[a] - selected[b], np.zeros(weight.size, bool))
        contrasts[f"{a}-{b}"] = {k: paired[k] for k in ("mean", "by_seed", "ci_95")}
    return dict(pairs=int(mask.sum()), accounts=len(accounts), weight=float(weight.sum()),
                share=float(weight.sum()/val.weight.sum()), nll=nll, contrasts=contrasts)


def summarize(root, reference, seeds=base.SEEDS, features=None):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(base.SEEDS):
        raise ValueError("Expected distinct seeds from 0, 1, 2")
    val = base.validation_set(base.development_rows())
    common, runs, lengths, metrics, losses = read_results(
        root, reference, seeds, val, base.digest(base.data.SPLIT))
    nps, families = base.validation_features(val, lengths, features)
    if families is None:
        raise ValueError("Need mapset metadata or --val-features for mapset sensitivity")
    if features is not None:
        common["val_features_sha256"] = base.digest(features)
    masks = base.group_masks(val, lengths, nps)
    readouts = {}
    for name, values in losses.items():
        groups = {key: group_report(val, values, mask) for key, mask in masks.items()}
        sensitivity = {
            f"{a}-{b}": base.family_sensitivity(val, np.subtract(values[a], values[b]).mean(0), families)
            for a, b in PRIMARY
        }
        readouts[name] = dict(by_seed=metrics[name], groups=groups, leave_one_mapset_out=sensitivity)
    return dict(split="val", coverage=val.coverage, seeds=list(seeds), arms=list(ARMS),
                common=common, runs=runs, long_if_frames_gt=base.LONG_FRAMES, high_if_nps_gt=base.NPS_CUT,
                primary=[f"score/overall/{a}-{b}" for a, b in PRIMARY], readouts=readouts,
                notes=["G60 uses the archived G checkpoint rescored with A, G0 and G16.",
                       "Reference deltas are G60 minus archived G. Other contrasts are first minus second.",
                       "Each seed, arm and readout fits its scale on full validation. Groups retain record weights.",
                       "95% intervals resample participating accounts 2000 times after seed averaging.",
                       "Mapset sensitivity holds scales and weights fixed. score_p02 is secondary."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=base.data.RUN_DIR / "context_fixed")
    parser.add_argument("--reference-dir", type=Path, default=base.data.RUN_DIR / "context")
    parser.add_argument("--seeds", type=int, choices=base.SEEDS, nargs="+", default=list(base.SEEDS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--val-features", type=Path)
    args = parser.parse_args()
    result = summarize(args.run_dir, args.reference_dir, args.seeds, args.val_features)
    suffix = "" if args.seeds == list(base.SEEDS) else "_seeds_" + "_".join(map(str, args.seeds))
    path = args.output or args.run_dir / f"summary{suffix}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    base.dump(path, result)
    print(path)
    for seed, run in result["runs"].items():
        print("G60 vs archived G", seed, run["reference"])
    for name, readout in result["readouts"].items():
        for group, stats in readout["groups"].items():
            print(name, group, stats["pairs"], "pairs", stats["nll"])
            for contrast, row in stats["contrasts"].items():
                print(contrast, f"{row['mean']:+.6f}", "CI", *row["ci_95"], "seeds", *row["by_seed"])


if __name__ == "__main__":
    main()
