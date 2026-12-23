"""Paired A/C/D/E/G validation results for the P4 context experiment.

Run from the repository root with --seeds 0 for a single completed seed.
The main readout uses a=0.1. The a=0.2 readout is a scoring sensitivity check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_eval import SEEDS, development_rows, paired_contrast, validation_set  # noqa: E402
from dcr.cnn_history_train import digest, dump  # noqa: E402
from scripts.cnn_history_groups import chart_features  # noqa: E402

ARMS = "ACDEG"
CONTRASTS = ("ED", "EC", "EG", "EA", "DC")
READOUTS = {"score": "validation", "score_p02": "validation_p02"}
NPS_CUT = 9.096009852756197
LONG_FRAMES = 12000
COMMON = ("split_sha256", "cache_sha256", "context_code_sha256", "context_train_sha256",
          "warm_budget", "budget")
WARM = ("warm_steps", "warm_views", "warm_sha256", "schedule_sha256")
CONTEXT = ("init_sha256", "steps", "views")


def check_shared(path, shared, row, keys):
    for key in keys:
        if not row.get(key) or row[key] != shared.setdefault(key, row[key]):
            raise ValueError(f"{path}: missing or unmatched {key}")


def read_results(root, seeds, val, split_hash):
    """Reject unmatched starts or incomplete arm sets before computing contrasts."""
    shared = dict(split_sha256=split_hash)
    provenance = {}
    metrics = {name: {a: [] for a in ARMS} for name in READOUTS}
    losses = {name: {a: [] for a in ARMS} for name in READOUTS}
    lengths = None
    for seed in seeds:
        matched = provenance[seed] = {"scores": {}}
        for arm in ARMS:
            folder = root / str(seed) / arm
            row = json.loads((folder / "result.json").read_text())
            path = folder / "val_scores.csv"
            if (row["seed"], row["arm"]) != (seed, arm) or row["val_scores_sha256"] != digest(path):
                raise ValueError(f"{folder}: invalid seed, arm or score file digest")
            check_shared(folder, shared, row, COMMON)
            check_shared(folder, matched, row, WARM)
            if arm == "A":
                if row["steps"] or row["views"] or row["init_sha256"] is not None:
                    raise ValueError(f"{folder}: A must be the shared warm endpoint")
            else:
                check_shared(folder, matched, row, CONTEXT)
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
            for name, field in READOUTS.items():
                values = frame[name].to_dict()
                scores = val.evaluate(values)
                for key, value in scores.items():
                    np.testing.assert_allclose(value, row[field][key], rtol=1e-6, atol=1e-8,
                                               err_msg=f"{path}: mismatched {field}/{key}")
                metrics[name][arm].append(scores)
                losses[name][arm].append(val.losses(val.vector(values), scores["beta"]))
    return shared, provenance, lengths, metrics, losses


def group_masks(val, lengths, nps):
    long = lengths > LONG_FRAMES
    high = nps > NPS_CUT
    both_long = long[val.ia] & long[val.ib]
    return {
        "overall": np.ones(len(val.y), dtype=bool),
        "both_long_high": both_long & high[val.ia] & high[val.ib],
        "both_short": ~(long[val.ia] | long[val.ib]),
        "both_long_mixed_density": both_long & (high[val.ia] != high[val.ib]),
    }


def group_report(val, losses, mask):
    # Keep the original record weights and each seed's full-validation beta.
    # Renumber only participating accounts for the paired bootstrap.
    accounts, codes = np.unique(val.account[mask], return_inverse=True)
    weight = val.weight[mask]
    if not weight.size:
        raise ValueError("No validation pairs in a required group")
    subset = SimpleNamespace(account=codes, weight=weight)
    restricted = {a: np.asarray(values)[:, mask] for a, values in losses.items()}
    nll = {a: float(np.average(values.mean(axis=0), weights=weight)) for a, values in restricted.items()}
    contrasts = {}
    for a, b in CONTRASTS:
        paired = paired_contrast(subset, restricted[a]-restricted[b], np.zeros(weight.size, bool))
        contrasts[f"{a}-{b}"] = {k: paired[k] for k in ("mean", "by_seed", "ci_95")}
    return dict(pairs=int(mask.sum()), accounts=len(accounts), weight=float(weight.sum()),
                share=float(weight.sum()/val.weight.sum()), nll=nll, contrasts=contrasts)


def family_sensitivity(val, delta, families):
    """Remove every pair touching one mapset, counting within-set pairs only once."""
    ids, codes = np.unique(families, return_inverse=True)
    left, right = codes[val.ia], codes[val.ib]
    different = left != right

    def retained(values):
        removed = np.bincount(left, weights=values, minlength=len(ids))
        removed += np.bincount(right[different], weights=values[different], minlength=len(ids))
        return values.sum() - removed

    after = retained(delta*val.weight) / retained(val.weight)
    base = np.average(delta, weights=val.weight)
    top = np.argsort(-np.abs(after-base))[:5]
    return dict(min=float(after.min()), max=float(after.max()),
                most_influential=[dict(beatmapset_id=int(ids[i]), without=float(after[i])) for i in top])


def validation_features(val, lengths, features=None):
    """The cluster can use the small validation-only export in place of .osu files."""
    hashes = json.loads(data.SPLIT_INFO.read_text())["sources"]
    if digest(data.MANIFEST) != hashes["manifests/report_charts.csv.gz"]:
        raise ValueError("Unexpected chart manifest")
    checksums = pd.read_csv(data.MANIFEST).set_index("beatmap_id", verify_integrity=True).checksum
    if features is not None:
        table = pd.read_csv(features, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
        if (list(table.index) != val.ids or not table.checksum.equals(checksums.loc[val.ids])
                or not np.array_equal(table.n_frames.to_numpy(), lengths)
                or not np.isfinite(table.nps).all() or not (table.nps > 0).all()
                or not (table.beatmapset_id > 0).all()):
            raise ValueError("Validation feature table does not match the pinned charts")
        return table.nps.to_numpy(), table.beatmapset_id.to_numpy()
    nps = np.array([chart_features(i, checksums.at[i], length)["nps"]
                    for i, length in zip(val.ids, lengths)])
    metadata = data.SPLIT.with_name("beatmap_meta_full.csv")
    families = None
    if metadata.exists():
        if digest(metadata) != hashes["data/processed/beatmap_meta_full.csv"]:
            raise ValueError("Unexpected mapset metadata")
        families = (pd.read_csv(metadata, usecols=["beatmap_id", "beatmapset_id"])
                    .set_index("beatmap_id", verify_integrity=True).loc[val.ids, "beatmapset_id"].to_numpy())
    return nps, families


def summarize(root, seeds=SEEDS, features=None):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(SEEDS):
        raise ValueError("Expected distinct seeds from 0, 1, 2")
    val = validation_set(development_rows())
    common, runs, lengths, metrics, losses = read_results(root, seeds, val, digest(data.SPLIT))
    nps, families = validation_features(val, lengths, features)
    masks = group_masks(val, lengths, nps)
    if features is not None:
        common["val_features_sha256"] = digest(features)
    readouts = {}
    for name in READOUTS:
        groups = {k: group_report(val, losses[name], mask) for k, mask in masks.items()}
        delta = np.subtract(losses[name]["E"], losses[name]["D"]).mean(axis=0)
        sensitivity = family_sensitivity(val, delta, families) if families is not None else None
        readouts[name] = dict(by_seed=metrics[name], groups=groups, leave_one_mapset_out_ED=sensitivity)
    main = readouts["score"]["groups"]["overall"]["contrasts"]
    eligible = set(seeds) == set(SEEDS) and common["warm_budget"] == 100000 and common["budget"] == 50000
    advance = (main["E-D"]["mean"] <= -.002 and sum(v < 0 for v in main["E-D"]["by_seed"]) >= 2
               and main["E-C"]["mean"] < 0)
    return dict(split="val", coverage=val.coverage, seeds=list(seeds), arms=list(ARMS),
                common=common, runs=runs, long_if_frames_gt=LONG_FRAMES, high_if_nps_gt=NPS_CUT,
                primary="score/overall/E-D", readouts=readouts, advance=advance if eligible else None,
                notes=["Each arm and readout fits one positive scale per seed on full validation.",
                       "NLL uses record weights. Differences are first minus second.",
                       "95% intervals resample participating accounts 2000 times after seed averaging.",
                       "Advance is defined only for three seeds at the 100k + 50k budget.",
                       "Mapset sensitivity holds scales and record weights fixed, null if metadata is absent."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=data.RUN_DIR / "context")
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=list(SEEDS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--val-features", type=Path, help="Pinned validation-only chart feature export")
    args = parser.parse_args()
    result = summarize(args.run_dir, args.seeds, args.val_features)
    suffix = "" if args.seeds == list(SEEDS) else "_seeds_" + "_".join(map(str, args.seeds))
    path = args.output or args.run_dir / f"summary{suffix}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    dump(path, result)
    print(path, "advance", result["advance"])
    for name, readout in result["readouts"].items():
        for group, stats in readout["groups"].items():
            print(name, group, stats["pairs"], "pairs", stats["nll"])
            for contrast, row in stats["contrasts"].items():
                print(contrast, f"{row['mean']:+.6f}", "CI", *row["ci_95"], "seeds", *row["by_seed"])


if __name__ == "__main__":
    main()
