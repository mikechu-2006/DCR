"""Compact tables for the Old50 query ablation and validation-only training trajectories."""

import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_threshold50_eval as ev

ROOT, t = ev.ROOT, ev.t


def trajectory():
    ds = ev.e.p4.evaluation("val")
    family = ev.e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    frames = ev.e.p4.ChartCache().frames
    records = {}
    for stage in ("warm", "joint"):
        pred = {}
        for arm in t.ARMS:
            scores = []
            for seed in ev.SEEDS:
                base = t.old.ROOT if arm == "Old50" else ROOT / arm
                folder = base / "B" / seed / stage
                cfg = ev.read(folder / "config.json")
                assert t.job.check(folder, cfg)
                ref = ev.read(ROOT / "plans" / f"{seed}.json")["stages"][stage]
                t.validate_config(cfg, ref["config"])
                scores.append(
                    ev.factor.read_scores(folder / "val_scores.csv", ds, frames)
                )
            pred[arm] = np.mean(scores, axis=0)
        fields, _ = ev.metrics(ds, family, pred, None)
        records[stage] = {
            k: float(np.average(v, weights=ds.weight))
            for k, v in fields.items()
            if not k.endswith(".bt")
        }
    return records


def rows(data):
    for mode, report in data["modes"].items():
        for a, readout in report["readouts"].items():
            for arm in t.ARMS:
                for mask, result in readout["ensemble"].items():
                    avg = readout["single"][mask]["metrics"]
                    ens = result["metrics"]
                    yield dict(
                        split=data["split"],
                        mode=mode,
                        readout=a,
                        group=mask,
                        pairs=result["pairs"],
                        arm=arm,
                        ensemble_nll=ens[arm + ".sat"],
                        ensemble_acc=ens[arm + ".acc"],
                        d_only_nll=ens[arm + "d.sat"],
                        single_nll=avg[arm + ".sat"],
                        single_acc=avg[arm + ".acc"],
                        **{
                            f"seed{s}_{k}": readout["seeds"][s]
                            .get(mask, {})
                            .get(arm + "." + k)
                            for s in ev.SEEDS
                            for k in ("sat", "acc")
                        },
                    )


def main():
    dest = ROOT / "evaluation"
    val = ev.read(dest / "validation.json")
    test = ev.read(dest / "heldout.json")
    assert test["validation"] == ev.sha(dest / "validation.json")
    assert val["proof"] == test["proof"] and val["source"] == ev.sha(ev.__file__)
    table = [*rows(val), *rows(test)]
    with (dest / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for arm, seeds in val["proof"].items():
        seconds = sum(
            stage["seconds"]
            for row in seeds.values()
            for stage in row["stages"].values()
        )
        print(arm, "GPU hours", round(seconds / 3600, 3))
    for row in table:
        if row["group"] == "all":
            print(
                row["split"],
                row["mode"],
                row["readout"],
                row["arm"],
                *(
                    round(row[k], 6)
                    for k in (
                        "ensemble_nll",
                        "ensemble_acc",
                        "single_nll",
                        "single_acc",
                        "d_only_nll",
                    )
                ),
            )


if __name__ == "__main__":
    ev.dump(ROOT / "evaluation" / "trajectory.json", trajectory())
    main()
