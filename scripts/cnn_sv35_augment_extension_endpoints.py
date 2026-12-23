"""Secondary endpoint diagnostics for the HA budget study, train and val only."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_extension_summary as report
from scripts import master_table_fixed180 as bt
from scripts.cnn_sv35_calibration import CalibrationCV, make_folds


def source(arm, budget, seed):
    if budget == 30:
        if arm == "HA":
            return report.ROOT.parent / "HA" / str(seed) / "joint"
        return report.study.ROOT / str(seed) / "H60"
    if arm == "HA":
        return report.ROOT / str(budget) / str(seed)
    return report.SOLO / f"solo{seed}"


def main():
    root = report.ROOT
    primary = report.read(root / "summary.json")
    cv = CalibrationCV()
    full = cv.val
    dan = report.p4.evaluation("val", dan=True)
    if dan.ids != full.ids:
        raise ValueError("Inconsistent validation ordering")
    cv.val = dan
    cv.folds["family"] = list(make_folds(dan, cv.family, "family", cv.fold_seed))
    cv.masks = report.study.duration_masks(dan, cv.frames)
    archive = report.read(root.parent / "curves/analysis.json")["train"]["by_seed"]
    rows = report.p4.load_records("train")
    ids = sorted(map(int, rows.beatmap_id.unique()))
    pairs = bt.pairs(rows, {k: i for i, k in enumerate(ids)})
    weight = bt.weights("record", pairs["pn"], pairs["n_players"])
    if len(weight) != report.p4.manifest()["coverage"]["train"]["pairs"]:
        raise ValueError("Wrong train partition")
    raw, train = {}, {}
    exploratory = [62] if 70 in primary["budget"]["completed"] else []
    candidate = []
    for arm, budgets in [("H60", [30, 50]), ("HA", primary["budget"]["completed"]+exploratory)]:
        for budget in budgets:
            key = f"{arm}@{budget}"
            raw[key], values = {}, []
            for s in report.SEEDS:
                if budget == 62:
                    point = primary["points"][key][str(s)]
                    parent = root / "70" / str(s)
                    prefix = "step" + str(point["step"])
                    files = report.read(parent / "result.json")["files"]
                    for name in ("snapshot.pt", "val_scores.csv"):
                        if report.sha(parent / prefix / name) != files[f"{prefix}/{name}"]:
                            raise ValueError("Incorrect 620k snapshot")
                    raw[key][s] = cv.read_scores(parent / prefix / "val_scores.csv")
                    candidate.append(dict(seed=s, views=point["views"], step=point["global_step"],
                                          file=f"70/{s}/{prefix}/snapshot.pt", sha256=files[f"{prefix}/snapshot.pt"]))
                    continue
                path = source(arm, budget, s)
                row = report.read(path / "result.json")
                expected = row.get("files", {}).get("val_scores.csv", row.get("val_scores_sha256"))
                if report.sha(path / "val_scores.csv") != expected:
                    raise ValueError(f"Unverified validation scores at {path}")
                raw[key][s] = cv.read_scores(path / "val_scores.csv")
                if budget == 30:
                    probe = archive[arm]["30"][str(s)]
                    report.require(probe, path, sha=report.sha(path / "final.pt"),
                                   pairs=len(weight), code=arm, seed=s, stage="joint")
                    values.append(probe["train"])
                    continue
                csv = path / "train_scores.csv"
                if report.sha(csv) != row["files"]["train_scores.csv"]:
                    raise ValueError(f"Unverified training scores at {path}")
                table = pd.read_csv(csv, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
                np.testing.assert_array_equal(sorted(table.index), ids)
                x = table.loc[ids, "score"].to_numpy()
                z = x[pairs["ib"]] - x[pairs["ia"]]
                values.append(float(np.average(np.logaddexp(0., z)-pairs["y"]*z, weights=weight)))
            if values:
                train[key] = dict(by_seed=values, mean=float(np.mean(values)))
    out = dict(train_pairs=len(weight), train=train, val_dan=report.analyze(cv, raw), candidate_62=candidate)
    for name, values in out["val_dan"]["models"].items():
        if name.endswith("@30"):
            ref = report.read(root.parent / "summary.json")["dan"]["models"][name.split("@")[0]]
            np.testing.assert_allclose(values["single"]["nll"], ref["oof"], atol=1e-12, rtol=0)
        print(name, "train", round(train[name]["mean"], 6) if name in train else "n/a", "val 96.5%",
              *(round(values[k]["nll"], 6) for k in report.MODES))
    (root / "endpoints.json").write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
