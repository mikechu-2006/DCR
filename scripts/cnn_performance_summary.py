"""Validate and summarize the complete five-arm, three-seed P4 Performance matrix."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data  # noqa: E402
from dcr.cnn_history_eval import SEEDS, development_rows, validation_set  # noqa: E402


ARMS = {"A": ("bt", 2), "B": ("variance", 1), "C": ("variance", 2),
        "D": ("logistic", 1), "E": ("logistic", 2)}
READOUTS = ("integrated", "segment_weighted", "q95", "q97", "q98", "q99")
SUMMARY_FIELDS = ("nll", "accuracy", "beta", "loo_mae_pp", "loo_rmse_pp", "common_mae_pp",
                  "common_rmse_pp", "median_gain_99_95", "median_local_sd", "median_active_mass_97")
SCALAR_FIELDS = ("scale", "loo_mae_pp", "loo_rmse_pp", "loo_bias_pp", "loo_clip_fraction")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _match(path, actual, expected):
    for key, value in expected.items():
        if key not in actual or actual[key] != value:
            raise ValueError(f"{path}: missing or mismatched {key}")


def _shared(path, config, target, keys):
    for key in keys:
        if not config.get(key) or config[key] != target.setdefault(key, config[key]):
            raise ValueError(f"{path}: missing or mismatched {key}")


def _check_metrics(path, metrics, val, arm, loo_records):
    primary = "bt04" if arm == "A" else "integrated"
    _match(path, metrics, {"loo_records": loo_records})
    if metrics.get("primary", primary) != primary or metrics.get("power", ARMS[arm][1]) != ARMS[arm][1]:
        raise ValueError(f"{path}: unexpected primary or power")
    if not np.isfinite([metrics[k] for k in SUMMARY_FIELDS]).all():
        raise ValueError(f"{path}: nonfinite metrics")
    if arm == "A":
        for power in ("1", "2"):
            scalar = metrics["bt_scalar"][power]
            if not np.isfinite([scalar[k] for k in SCALAR_FIELDS]).all() or scalar["scale"] < 0:
                raise ValueError(f"{path}: invalid train-calibrated BT scalar for power {power}")
    table = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    if primary in table and not table.score.equals(table[primary]):
        raise ValueError(f"{path}: score differs from {primary}")
    scores = table.score.to_dict()
    measured = val.evaluate(scores)
    for key, value in measured.items():
        reported = metrics["accuracy" if key == "acc_record" else key]
        expected = [reported, metrics["readouts"][primary][key]]
        if not np.allclose(expected, value, rtol=1e-6, atol=1e-9):
            raise ValueError(f"{path}: failed to reproduce {key}")
    for name in READOUTS:
        readout = metrics["readouts"][name]
        if not np.isfinite([readout[key] for key in measured]).all():
            raise ValueError(f"{path}: nonfinite {name} readout")
    metrics.update(nll=measured["nll"], accuracy=measured["acc_record"], beta=measured["beta"])
    metrics["readouts"][primary] = measured
    return val.losses(val.vector(scores), measured["beta"])


def _delta(differences):
    return {"by_seed": differences.tolist(), "mean": float(differences.mean())}


def _interval(val, avg_delta):
    """Pointwise paired 95% interval, resampling entire validation accounts."""
    size = np.bincount(val.account, weights=val.weight)
    totals = np.bincount(val.account, weights=avg_delta * val.weight)
    rng = np.random.default_rng(20261201)
    samples = np.empty(2000)
    for i in range(0, len(samples), 100):
        draw = rng.integers(len(size), size=(100, len(size)))
        samples[i:i+100] = totals[draw].sum(axis=1) / size[draw].sum(axis=1)
    return np.quantile(samples, [.025, .975]).tolist()


def summarize(root, cache_dir=data.CACHE_DIR):
    """Read validation scores after every endpoint is committed, with no test evaluation."""
    folders = {(seed, arm): root / str(seed) / arm for seed in SEEDS for arm in ARMS}
    for folder in folders.values():
        for name in ("result.json", "final.pt", "val_scores.csv"):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
    index = cache_dir / "index.json"
    common = dict(cache_sha256=digest(index), split_sha256=json.loads(index.read_text())["split_sha256"])
    val = validation_set(development_rows())
    loo_records = int(val.rows.player_id.duplicated(keep=False).sum())
    configs, per_seed, hashes, matched = {}, {}, {}, {}
    losses = {arm: [] for arm in ARMS}
    for (seed, arm), folder in folders.items():
        row = json.loads((folder / "result.json").read_text())
        scores = folder / "val_scores.csv"
        files = dict(checkpoint_sha256=digest(folder / "final.pt"), val_scores_sha256=digest(scores))
        _match(folder, row, files)
        config = row["config"]
        steps, views = data.SCHEDULES[seed][0]
        objective, power = ARMS[arm]
        _match(folder, config, dict(seed=seed, arm=arm, steps=steps, views=views,
                                    schedule_sha256=data.PLAN_DIGESTS[seed], objective=objective, power=power))
        _shared(folder, config, common, ("split_sha256", "cache_sha256", "precision", "max_frames", "sources"))
        _shared(folder, config, matched.setdefault(seed, {}), ("init_sha256", "observations_sha256"))
        tau = config["tau"]
        if objective == "logistic" and (tau is None or not np.isfinite(tau) or tau <= 0):
            raise ValueError(f"{folder}: invalid logistic tau")
        _match(folder, config, configs.setdefault(arm, dict(objective=objective, power=power, tau=tau)))
        matched[seed].update(steps=steps, views=views, schedule_sha256=config["schedule_sha256"])
        metrics = row["metrics"]
        losses[arm].append(_check_metrics(scores, metrics, val, arm, loo_records))
        per_seed.setdefault(arm, []).append(metrics)
        hashes.setdefault(arm, []).append(files)

    def series(arm, field):
        return np.asarray([record[field] for record in per_seed[arm]])

    def scalar_series(power, field):
        return np.asarray([record["bt_scalar"][str(power)][field] for record in per_seed["A"]])

    scalar_means = {p: {k: float(scalar_series(p, k).mean()) for k in SCALAR_FIELDS}
                    for p in ("1", "2")}
    means, readout_means, deltas, calibrated, full_minus_common = {}, {}, {}, {}, {}
    for arm in ARMS:
        means[arm] = {k: float(series(arm, k).mean()) for k in SUMMARY_FIELDS}
        names = (*READOUTS, "bt04") if arm == "A" else READOUTS
        readout_means[arm] = {
            name: {k: float(np.mean([record["readouts"][name][k] for record in per_seed[arm]]))
                   for k in ("nll", "acc_record", "beta")} for name in names
        }
        if arm == "A":
            continue
        deltas[arm] = {k: _delta(series(arm, k) - series("A", k))
                       for k in ("nll", "accuracy", "loo_mae_pp", "loo_rmse_pp")}
        deltas[arm]["nll"]["ci_95"] = _interval(val, np.subtract(losses[arm], losses["A"]).mean(0))
        power = ARMS[arm][1]
        calibrated[arm] = dict(power=power, **{
            k: _delta(series(arm, k) - scalar_series(power, k)) for k in ("loo_mae_pp", "loo_rmse_pp")
        })
        full_minus_common[arm] = {
            k: _delta(series(arm, f"loo_{k}") - series(arm, f"common_{k}"))
            for k in ("mae_pp", "rmse_pp")
        }
    return dict(
        split="val", coverage=val.coverage, loo_records=loo_records, seeds=list(SEEDS),
        arms=configs, common=common, matched=matched, hashes=hashes, per_seed=per_seed,
        means=means, readout_means=readout_means, deltas_vs_A=deltas, full_minus_common=full_minus_common,
        bt_scalar_means=scalar_means, deltas_vs_calibrated_A=calibrated,
        notes=[
            "Primary NLL uses BT a=0.4 for A and the record-weighted training ACC integral for B-E.",
            "Each primary beta is fitted again on validation. Metrics are averaged after scoring each seed.",
            "Primary LOO deltas use A's scalar proxy calibrated on training at the matching power.",
            "A has raw BT score units. Its uncalibrated LOO errors and LOO fields of deltas_vs_A are exploratory.",
            "LOO measures best visible smoothed ACC in percentage points. Negative full minus common favors full.",
            "NLL intervals resample validation accounts 2000 times with fixed models and calibration.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=data.RUN_DIR / "performance")
    parser.add_argument("--cache-dir", type=Path, default=data.CACHE_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.run_dir, args.cache_dir)
    path = args.output or args.run_dir / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        tmp.write(payload)
    os.replace(tmp.name, path)
    print(path)
    for arm in ARMS:
        print(arm, result["means"][arm])
    print("Calibrated BT for LOO", result["bt_scalar_means"])
    print("LOO changes against calibrated BT", result["deltas_vs_calibrated_A"])


if __name__ == "__main__":
    main()
