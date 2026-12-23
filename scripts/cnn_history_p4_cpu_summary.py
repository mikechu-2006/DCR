"""Re-evaluate paired 5 Hz pilots on P4 validation, including the readout swaps.

python -B scripts/cnn_history_p4_cpu_summary.py --budget 10000 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data  # noqa: E402
from dcr import cnn_history_train as train  # noqa: E402
from dcr.cnn_history_eval import EvalSet, paired_contrast  # noqa: E402
from scripts import cnn_history_p4_cpu as pilot  # noqa: E402


def check(label, obj, expected):
    for k, v in expected.items():
        if obj.get(k) != v:
            raise ValueError(f"{label}: unexpected {k}, {obj.get(k)} vs {v}")


def summarize(directory, budget, seeds):
    rows = data.load_records()
    rows = rows[rows.split.isin(["train", "val"])]
    val = EvalSet(rows, "val")
    cache = data.ChartCache(data.CACHE_DIR)
    short = np.array([cache.frames[i] <= 12000 for i in val.ids])
    short_pairs = short[val.ia] & short[val.ib]
    provenance = dict(split_sha256=train.digest(data.SPLIT),
                      cache_sha256=train.digest(data.CACHE_DIR / "index.json"),
                      script_sha256=train.digest(pilot.__file__),
                      coverage=val.coverage, budget=budget)
    check("cache", cache.index, dict(split_sha256=provenance["split_sha256"],
                                     manifest_sha256=train.digest(data.MANIFEST)))
    names = None
    schedules, stats, losses = {}, {}, {}
    for seed in seeds:
        folder = directory / f"seed_{seed}"
        report = json.loads((folder / "summary.json").read_text())
        plan = data.sample_plan(rows, seed, budget=budget)
        scheduled = dict(seed=seed, views=sum(len(it[1]) for it in plan), steps=len(plan),
                         train_charts=len({bid for it in plan for bid in it[0]}),
                         schedule_sha256=train.plan_digest(plan))
        check(folder, report, dict(**scheduled, **provenance))
        schedules[seed] = scheduled
        if names is None:
            names = report["pools"]
            if not names or len(set(names)) != len(names) or not set(names) <= set(pilot.POOLS):
                raise ValueError(f"Invalid pooling list: {names}")
        if report["pools"] != names or set(report["results"]) != set(names):
            raise ValueError(f"Incomplete or unmatched pools for seed {seed}")
        for fit in names:
            table = pd.read_csv(folder / f"{fit}.csv", index_col="beatmap_id")
            if list(table.columns) != names or list(table.index) != val.ids:
                raise ValueError(f"Missing or misordered validation predictions: {seed}/{fit}")
            for readout in names:
                d = table[readout].to_numpy()
                actual = val.evaluate(table[readout].to_dict())
                saved = report["results"][fit]["validation_readouts"][readout]
                for key, score in actual.items():
                    np.testing.assert_allclose(score, saved[key], rtol=1e-6, atol=1e-8)
                    if fit == readout:
                        np.testing.assert_allclose(score, report["results"][fit]["validation"][key],
                                                   rtol=1e-6, atol=1e-8)
                key = fit, readout
                stats.setdefault(key, []).append(actual)
                losses.setdefault(key, []).append(val.losses(d, actual["beta"]))
    results = {fit: {} for fit in names}
    for (fit, readout), records in stats.items():
        results[fit][readout] = {
            "by_seed": records,
            "mean_record_nll": float(np.mean([v["nll"] for v in records])),
            "mean_accuracy": float(np.mean([v["acc_record"] for v in records])),
        }

    def compare(a, b):
        return paired_contrast(val, np.subtract(losses[a], losses[b]), short_pairs)

    ref = names[0]
    contrasts = {}
    for name in names[1:]:
        contrasts[name] = {
            "retrained": compare((name, name), (ref, ref)),
            "swap_only": compare((ref, name), (ref, ref)),
            "training_at_same_readout": compare((name, name), (ref, name)),
        }
    return dict(**provenance, split="val", seeds=seeds, pools=names, baseline=ref,
                schedules=schedules, train_then_readout=results, contrasts=contrasts,
                notes=["Arithmetic means of validation metrics across seeds, no prediction ensembling.",
                       "Each training/readout cell fits a separate positive validation scale per seed.",
                       "Negative differences favor the candidate. Intervals resample whole accounts "
                       "2000 times after paired seed averaging, conditional on fitted scales."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=10000)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.budget < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected a positive budget and distinct seeds")
    directory = data.RUN_DIR / "cpu_pilot" / f"budget_{args.budget}"
    result = summarize(directory, args.budget, args.seeds)
    default = "validation.json" if args.seeds == [0, 1, 2] else (
        "validation_seeds_" + "_".join(map(str, args.seeds)) + ".json")
    output = args.output or directory / default
    output.parent.mkdir(exist_ok=True, parents=True)
    train.dump(output, result)
    print(output)
    print("train/readout", *result["pools"])
    for fit, columns in result["train_then_readout"].items():
        print(fit, *(f"{v['mean_record_nll']:.6f}" for v in columns.values()))
    for candidate, contrasts in result["contrasts"].items():
        for name, row in contrasts.items():
            print(candidate, name, f"{row['mean']:+.6f}", "CI", *(f"{x:+.6f}" for x in row["ci_95"]),
                  "seeds", *(f"{x:+.6f}" for x in row["by_seed"]))


if __name__ == "__main__":
    main()
