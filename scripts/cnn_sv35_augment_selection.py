"""Post-hoc sensitivity to picking one HA checkpoint across all seeds.

For each pair of chart-set folds, keep both folds out of the slope fits AND
the checkpoint choice. Score all candidates on the same held-out comparisons.
This is still exploratory work on validation, not independent retraining.
"""
from collections import Counter
import json

import numpy as np

from scripts import cnn_sv35_augment_extension_summary as ext
from scripts.cnn_sv35_calibration import fit_slope


def run():
    root = ext.ROOT
    report = ext.read(root / "summary.json")
    cv = ext.audit.CalibrationCV()
    ds = cv.val
    stages = report["budget"]["completed"]
    if 70 not in stages:
        raise ValueError("Requires complete runs through 700k")
    raw = {}
    for key, pts in report["points"].items():
        if not key.startswith("HA@"):
            continue
        k = int(key.split("@")[1])
        if k > 70 or len(pts) != 3 or any(row["provisional"] for row in pts.values()):
            continue
        members = []
        for s, info in sorted(pts.items()):
            if k == 30:
                path = root.parent / "HA" / s / "joint"
                source, filename = path, "val_scores.csv"
            else:
                end = 50 if k <= 50 else 70
                source = root / str(end) / s
                path = source if k == end else source / f"step{info['step']}"
                filename = (path / "val_scores.csv").relative_to(source).as_posix()
            csv = path / "val_scores.csv"
            if ext.sha(csv) != ext.read(source / "result.json")["files"][filename]:
                raise ValueError("Validation snapshot checksum changed")
            members.append(cv.read_scores(csv))
        raw[k] = np.stack([*members, np.mean(members, axis=0)])
    times = sorted(raw)
    if len(times) != 25:
        raise ValueError("Expected 25 common HA points")
    weights = ds.weight
    metrics = {}
    for k in times:
        values = raw[k]
        metrics[k] = values[:, ds.ib] - values[:, ds.ia]
    names = ("single", "raw_mean")
    selected = {name: np.full(len(weights), np.nan) for name in names}
    reference = {name: {k: np.full(len(weights), np.nan) for k in (50, 62, 70)} for name in names}
    choices = []
    for label, fit, ev in cv.folds["family"]:
        candidates = {name: {} for name in names}
        for k, delta in metrics.items():
            beta = [fit_slope(d[fit], ds.y[fit], weights[fit]) for d in delta]
            z = np.asarray(beta)[:, None] * delta
            loss = np.logaddexp(0., z) - ds.y * z
            for name, v in zip(names, (loss[:3].mean(0), loss[3]), strict=True):
                candidates[name][k] = (float(np.average(v[fit], weights=weights[fit])), v[ev])
                if k in reference[name]:
                    reference[name][k][ev] = v[ev]
        choice = dict(group=label, share=float(weights[ev].sum()/weights.sum()))
        for name in names:
            k = min(times, key=lambda t: candidates[name][t][0])
            choice[name] = k
            selected[name][ev] = candidates[name][k][1]
        choices.append(choice)
    result = dict(folds=choices)
    for name in names:
        values = reference[name]
        for k, v in values.items():
            np.testing.assert_allclose(np.average(v, weights=weights),
                                       report["models"][f"HA@{k}"][name]["nll"], atol=1e-12, rtol=0)
        chosen = selected[name]
        pct = {k: sum(row["share"] for row in choices if row[name] == k)
               for k in times if any(row[name] == k for row in choices)}
        result[name] = dict(fold_counts=dict(Counter(c[name] for c in choices)), shares=pct,
                            nll=float(np.average(chosen, weights=weights)),
                            vs_fixed={k: float(np.average(chosen-v, weights=weights)) for k, v in values.items()})
        print(name, result[name])
    (root / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
