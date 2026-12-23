"""Validate and pool the saved position probes for an explicit P4 comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_diagnostics as diag, cnn_rf_summary as rf  # noqa: E402


def review(path):
    root = path.parent
    report = json.loads(path.read_text())
    if (report["split"], report["stage"], report["scale"]) != ("val", "joint", .4):
        raise ValueError("Expected a P4 validation summary for 300k")
    source = rf.base.digest(diag.__file__)
    tokens, results = None, {}
    for arm in report["arms"]:
        bands, shifts = [], []
        raw, attention = [], []
        for seed in report["seeds"]:
            directory = root / str(seed) / arm
            file = directory / "diagnostics.json"
            row = json.loads(file.read_text())
            checkpoint = report["runs"][str(seed)]["checkpoints"][arm]
            expect = dict(seed=seed, arm=arm, split="val", precision="bf16", scale=.4,
                          source_sha256=source, checkpoint_sha256=checkpoint)
            if (any(row.get(k) != v for k, v in expect.items()) or
                    rf.base.digest(directory / "final.pt") != checkpoint):
                raise ValueError(f"Unmatched probe in {file}")
            data = row["positions"]
            if tokens is None:
                tokens = data["tokens_50hz"]
            grad = data["gradients"]["all"]
            if (data["probe_seed"] != diag.PROBE_SEED or data["tokens_50hz"] != tokens
                    or data["count"] != 256 or len(tokens) != 256 or grad["total_l1"]["nonzero"] != 256):
                raise ValueError(f"Unmatched positions or zero gradients in {file}")
            p = grad["mean_chart_fraction"]
            profile = [sum(p[f"{s}_{i}_{j}"] for s in diag.SIDES)
                       for i, j in zip(diag.BANDS, diag.BANDS[1:])]
            profile[0] += p["center"]
            np.testing.assert_allclose(sum(profile), 1., atol=1e-10)
            shift = [data["absolute_score_shift"]["all"][s]["mean"] for s in diag.SIDES]
            if diag.RADII[arm] <= 800 and (any(shift) or any(profile[2:])):
                raise ValueError(f"Unexpected remote response in {file}")
            bands.append(profile)
            shifts.append(shift)
            if arm in rf.HYBRIDS:
                attention.append({key: values["mean"] for key, values in data["attention_by_batch"].items()})
            if arm.startswith("R"):
                intervention = row["raw_validation"]
                if (intervention["core_seconds"], intervention["phases"]) != (6, 8):
                    raise ValueError(f"Unexpected raw intervention in {file}")
                if arm == "R16" and intervention["absolute_chart_shift"]["maximum"] > 1e-6:
                    raise ValueError(f"Failed raw negative control in {file}")
                values = {"absolute_chart_shift": intervention["absolute_chart_shift"]["mean"]}
                for name in ("dan", "validation"):
                    item = intervention[name]
                    np.testing.assert_allclose(item["original"]["beta"], item["shuffled"]["beta"], atol=0, rtol=0)
                    delta = item["shuffled"]["nll"] - item["original"]["nll"]
                    np.testing.assert_allclose(delta, item["delta_nll"], atol=1e-12)
                    values[name + "_shuffled_minus_original_nll"] = delta
                for side in diag.SIDES:
                    values["absolute_local_shift_" + side] = data["absolute_score_shift"]["raw"][side]["mean"]
                raw.append(values)
        results[arm] = dict(gradient_fraction=np.mean(bands, axis=0).tolist(),
                            absolute_score_shift=np.mean(shifts, axis=0).tolist(),
                            bands_by_seed=bands, shifts_by_seed=shifts)
        for key, rows in (("raw_intervention", raw), ("attention_batch_means", attention)):
            if rows:
                means = {k: float(np.mean([v[k] for v in rows])) for k in rows[0]}
                results[arm][key] = dict(by_seed=rows, means=means)
                print(arm, key, means)
        print(arm, "gradient %", np.round(100*np.mean(bands, axis=0), 3),
              "shift", np.round(np.mean(shifts, axis=0), 5))
    return dict(seeds=report["seeds"], charts=len(tokens), bands_100hz=diag.BANDS, sides=diag.SIDES,
                source_sha256=source, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    path = parser.parse_args().summary
    rf.base.dump(path.with_name(path.stem + "_positions.json"), review(path))
