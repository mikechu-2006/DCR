"""Evaluate downloaded H60-NJS predictions on the frozen Beat Saber validation set."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_pairs import load_pairs
from scripts.beatsaber_sensitivity import resample

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "runs/beatsaber/seed0/external/no_reweight/raw.jsonl"
BASELINE = ROOT / "runs/beatsaber/njs300k"
STEM64 = ROOT / "runs/beatsaber/njs64_300k"
SEEDS = [0, 1, 2]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_data(data, pilot):
    manifest = json.loads((data / "manifest.json").read_text())
    frozen = json.loads((pilot / "summary.json").read_text())
    n, m = manifest["n_train"], manifest["n_val"]
    if (
        manifest["seeds"] != SEEDS
        or n != frozen["train"]["boards"]
        or m != frozen["val"]["boards"]
        or manifest["val_sha256"] != frozen["val_sha256"]
        or digest(pilot / "val.npz") != frozen["val_sha256"]
        or manifest["files"]["charts.npz"] != frozen["worker_sha256"]["charts.npz"]
    ):
        raise ValueError("Unexpected split, chart order or seeds")
    for name in ["charts.npz", "njs.npy", *(f"draws_{s}.npz" for s in SEEDS)]:
        if digest(data / name) != manifest["files"][name]:
            raise ValueError(f"Worker file changed: {name}")
    njs = np.load(data / "njs.npy", allow_pickle=False)
    if (
        njs.shape != (n + m,)
        or njs.dtype != np.float32
        or not np.isfinite(njs).all()
        or abs(float(njs[:n].mean())) > 1e-5
        or abs(float(njs[:n].std()) - 1) > 1e-5
        or not np.isfinite([manifest["njs_mean"], manifest["njs_std"]]).all()
        or manifest["njs_std"] <= 0
    ):
        raise ValueError("Invalid NJS feature")
    for seed in SEEDS:
        with np.load(data / f"draws_{seed}.npz", allow_pickle=False) as plan:
            i, j, y = plan["i"], plan["j"], plan["y"]
            if (
                int(plan["seed"]) != seed
                or int(plan["n_train"]) != n
                or not i.shape == j.shape == y.shape == (manifest["pairs"],)
                or i.dtype.kind not in "iu"
                or j.dtype.kind not in "iu"
                or (i == j).any()
                or min(i.min(), j.min()) < 0
                or max(i.max(), j.max()) >= n
                or not np.isin(y, [0, 0.5, 1]).all()
            ):
                raise ValueError(f"Invalid training draws for seed {seed}")
    val = load_pairs(pilot, "val")
    if len(val.boards) != m:
        raise ValueError("Wrong validation chart count")
    return manifest, frozen["val"], val


def protocol(config, seed, manifest, sha, *, baseline=None):
    steps = config["milestones"]
    draws = manifest["pairs"]
    if (
        config["seed"] != seed
        or config["draws"] != draws
        or config["model"] != ("H60-NJS-both-stem64" if baseline else "H60-NJS-both")
        or config["manifest_sha256"] != sha
        or not config["sources"]
        or config["threshold"] != 0.4
        or config["add_scale_after"] != draws // 3
        or any(
            config.get(k, manifest[k]) != manifest[k] for k in ("njs_mean", "njs_std")
        )
        or not steps
        or steps != sorted(set(steps))
        or steps[0] <= 0
        or steps[-1] != draws
    ):
        raise ValueError(f"Unexpected config for seed {seed}")
    if baseline is not None:
        base = json.loads((baseline / f"seed{seed}/config.json").read_text())
        protocol(base, seed, manifest, sha)
        additions = {"dcr/beatsaber_njs64.py", "scripts/beatsaber_njs64_train.py"}
        if (
            base["stem"] != [96, 96, 96]
            or base["model_parameters"] != 676515
            or config["stem"] != [64, 64, 96]
            or config["model_parameters"] != 614851
            or set(config["sources"]) != set(base["sources"]) | additions
            or any(config["sources"][k] != h for k, h in base["sources"].items())
            or any(
                config[k] != base[k]
                for k in (
                    "batch",
                    "lr",
                    "frames",
                    "milestones",
                    "njs_mean",
                    "njs_std",
                    "torch",
                )
            )
        ):
            raise ValueError(f"Unmatched 64/96 training configs for seed {seed}")
    keys = (
        "model",
        "add_scale_after",
        "milestones",
        "sources",
        "batch",
        "lr",
        "frames",
        "threshold",
    )
    return {k: config[k] for k in keys}


def prediction_hashes(path, seed):
    """Use the last logged hash per point when the worker logs are also present."""
    hashes = {}
    if path.is_file():
        with path.open() as f:
            for line in f:
                if not line.endswith("\n"):
                    break  # A running worker may still be appending its last line.
                row = json.loads(line)
                if row["seed"] != seed:
                    raise ValueError("Training log belongs to a different seed")
                if row["event"] == "validation":
                    hashes[row["seen"]] = row["sha256"]
    return hashes


def score(val, d, u, pairs):
    metrics = val.evaluate(d, u)
    if (
        metrics["pairs"] != pairs
        or metrics["oof_weight_share"] < 0.999999
        or metrics["nll"] is None
    ):
        raise ValueError("Incomplete validation or calibration")
    metrics["u_std"] = float(np.std(u))
    return metrics


def compare_raw(raw, val, d):
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    by_id = {r["id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != set(val.boards):
        raise ValueError("Unmatched or duplicate BeatLeader validation charts")
    stars = np.array([by_id[b]["Stars"] for b in val.boards], float)
    pa = np.array([by_id[b]["PredictedAcc"] for b in val.boards], float)
    if not np.isfinite(stars).all() or not ((pa >= 0) & (pa <= 1)).all():
        raise ValueError("Invalid BeatLeader scores")
    result = resample(val, dict(H60=d, raw_stars=stars, raw_predicted_acc=-pa))
    result["raw_sha256"] = digest(raw)
    return result


def replay_checks(folder, n_train):
    """Collect available 512-chart replays only when tied to their saved weights."""
    if not (folder / "replay").is_dir():
        return {}
    expected = np.sort(
        np.random.default_rng(20261228).choice(n_train, 512, replace=False)
    )
    checked = {}
    for seed in SEEDS:
        for step in (200000, 300000):
            path = folder / f"replay/seed{seed}_{step}.npz"
            if not path.is_file():
                continue
            state = folder / f"seed{seed}/state_{step}.pt"
            with np.load(path, allow_pickle=False) as f:
                ids, d, u, beta = f["ids"], f["d"], f["u"], f["beta"]
                if (
                    ids.dtype.kind not in "iu"
                    or not np.array_equal(np.sort(ids), expected)
                    or d.shape != ids.shape
                    or u.shape != ids.shape
                    or not np.isfinite(d).all()
                    or not np.isfinite(u).all()
                    or (np.abs(u) > 0.70001).any()
                    or beta.ndim != 0
                    or not np.isfinite(beta)
                    or beta <= 0
                    or not state.is_file()
                    or str(f["sha"]) != digest(state)
                ):
                    raise ValueError(f"Invalid training-chart replay: {path}")
            checked[path.name] = digest(path)
    return checked


def evaluate(folder, data, pilot, raw=RAW, *, baseline=None):
    """Allow partial seeds, but compare only complete, matched three-seed points."""
    manifest, summary, val = validate_data(data, pilot)
    sha = digest(data / "manifest.json")
    total = manifest["pairs"]
    output = dict(
        manifest_sha256=sha,
        draws=total,
        validation=summary,
        seeds={},
        ensemble={},
        seed_stats={},
        complete=False,
    )
    common = None
    pending = {}
    if baseline is not None:
        if folder.resolve() == baseline.resolve():
            raise ValueError("Stem64 must have a separate output directory")
        reference = json.loads((baseline / "validation.json").read_text())
        if (
            not reference["complete"]
            or reference["manifest_sha256"] != sha
            or reference["validation"] != summary
        ):
            raise ValueError("Unmatched frozen baseline")
        output["stem64_minus_96"] = {}
        output["replay"] = replay_checks(folder, manifest["n_train"])
    for seed in SEEDS:
        directory = folder / f"seed{seed}"
        config = directory / "config.json"
        if not config.is_file():
            continue
        params = protocol(
            json.loads(config.read_text()), seed, manifest, sha, baseline=baseline
        )
        if common is not None and params != common:
            raise ValueError("Training protocols differ across seeds")
        common = params
        output["seeds"][str(seed)] = {}
        hashes = prediction_hashes(directory / "metrics.jsonl", seed)
        for step in params["milestones"]:
            path = directory / f"val_{step}.npz"
            if path.is_file():
                pending.setdefault(step, {})[str(seed)] = (path, hashes.get(step))

    output["protocol"] = common
    if common:
        # Preserve the actual run's source hashes even if local development moved on.
        output["local_source_mismatches"] = [
            name
            for name, expected in common["sources"].items()
            if not (ROOT / name).resolve().is_relative_to(ROOT)
            or not (ROOT / name).is_file()
            or digest(ROOT / name) != expected
        ]
    for step, paths in sorted(pending.items()):
        predictions, records = [], []
        key = str(step)
        for seed, (path, expected) in paths.items():
            actual = digest(path)
            if expected and actual != expected:
                raise ValueError(f"Prediction differs from worker log: {path}")
            with np.load(path, allow_pickle=False) as f:
                d, u = f["d"].astype(float), f["u"].astype(float)
            if (np.abs(u) > 0.70001).any() or (
                step <= common["add_scale_after"] and u.any()
            ):
                raise ValueError(f"Invalid scale at {path}")
            stats = score(val, d, u, summary["pairs"])
            stats["prediction_sha256"] = actual
            output["seeds"][seed][key] = stats
            predictions.append((d, u))
            records.append(stats)
        if len(records) < len(SEEDS):
            continue
        d, u = np.mean(predictions, axis=0)
        output["ensemble"][key] = score(val, d, u, summary["pairs"])
        if baseline is not None and step in (200000, 300000):
            from scripts.beatsaber_njs_pairwise import compare

            old = []
            for seed in SEEDS:
                path = baseline / f"seed{seed}/val_{step}.npz"
                if (
                    digest(path)
                    != reference["seeds"][str(seed)][key]["prediction_sha256"]
                ):
                    raise ValueError(f"Changed baseline prediction: {path}")
                with np.load(path, allow_pickle=False) as f:
                    old.append((f["d"].astype(float), f["u"].astype(float)))
            output["stem64_minus_96"][key] = compare(
                val,
                (d, u),
                np.mean(old, axis=0),
                output["ensemble"][key],
                reference["ensemble"][key],
            )
        spread = {}
        for name in ("acc_record", "spearman_lw", "nll", "u_std"):
            values = [r[name] for r in records]
            if None not in values:
                spread[name] = dict(
                    mean=float(np.mean(values)), sd=float(np.std(values, ddof=1))
                )
        output["seed_stats"][key] = spread
        if step == total:
            output["complete"] = True
            if raw.is_file():
                output["sensitivity"] = compare_raw(raw, val, d)

    text = json.dumps(output, indent=2, allow_nan=False) + "\n"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, mode="w", delete=False) as f:
        f.write(text)
    Path(f.name).replace(folder / "validation.json")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    parser.add_argument(
        "--stem64",
        action="store_true",
        help="Pair the narrow stem with the frozen 96/96/96 baseline",
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/beatsaber/njs300k")
    )
    parser.add_argument(
        "--pilot", type=Path, default=Path("data/processed/beatsaber/pilot")
    )
    parser.add_argument("--raw", type=Path, default=RAW)
    args = parser.parse_args()
    args.folder = args.folder or (STEM64 if args.stem64 else BASELINE)
    options = vars(args)
    options["baseline"] = BASELINE if options.pop("stem64") else None
    print(json.dumps(evaluate(**options), indent=2))
