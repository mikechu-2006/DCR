"""Cost of keeping borderline charts, relative to removing all F >= 4.

Use identical account draws across populations, retaining their own normalized
weights. The fitted scales are held fixed during resampling.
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
from scripts import cnn_sv_extreme as study  # noqa: E402

REFERENCE = "active_4"
OUT = study.OUT
VERIFY = [
    "active_4",
    "active_5",
    "active_8",
    "motion_0.4",
    "active_motion40",
    "active_motion50",
    "hybrid_motion40",
    "hybrid_motion50",
    "hybrid_repeat50",
    "active_cs",
    "cs_2",
    "old_0.35",
]


def paired_interval(account, weights, deltas, draws=2000):
    # Columns are candidate populations. Every row is the same comparison.
    ix = np.unique(account, return_inverse=True)[1]
    mass = np.stack([np.bincount(ix, weights=w) for w in weights], axis=1)
    numerator = np.stack(
        [np.bincount(ix, weights=w * d) for w, d in zip(weights, deltas, strict=True)],
        axis=1,
    )
    rng = np.random.default_rng(20261217)
    samples = []
    for start in range(0, draws, 50):
        choice = rng.integers(len(mass), size=(min(50, draws - start), len(mass)))
        den = mass[choice].sum(1)
        values = numerator[choice].sum(1) / den
        samples.append(values - values[:, [0]])
    return np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0).T


def leave_family(ds, family, weights, deltas):
    _, f = np.unique(family, return_inverse=True)
    left, right = f[ds.ia], f[ds.ib]
    cross = left != right

    def kept(arr):
        a = np.bincount(left, weights=arr, minlength=f.max() + 1)
        b = np.bincount(right[cross], weights=arr[cross], minlength=len(a))
        return arr.sum() - a - b

    values = np.array(
        [kept(w * d) / kept(w) for w, d in zip(weights, deltas, strict=True)]
    )
    return values - values[0]


def audit(label, *, evidence=False):
    source = OUT / f"{label}_details.json"
    obj = json.loads(source.read_text())
    assert obj["source"] == study.digest(study.__file__)
    report = obj["rules"]
    f = study.features()
    masks = study.candidates(f)
    if evidence:
        from scripts import cnn_sv_evidence as ev

        source = OUT / f"{label}_evidence.json"
        extra = json.loads(source.read_text())
        assert extra["source"] == study.digest(ev.__file__)
        report = extra["rules"]
        masks = ev.evidence(f)
        label += "_evidence"
    rows = study.base.development_rows(with_train=True)
    val = study.base.validation_set(rows)
    vf = f[f.split == "val"]
    assert list(vf.index) == val.ids
    vi, segments, dan, _ = study.base.comparisons(val, vf, {})
    family = (
        pd.read_csv(study.RUN / "val_features.csv", index_col="beatmap_id")
        .loc[val.ids]
        .beatmapset_id.to_numpy()
    )
    scores = study.native_scores(obj["model"], obj["seeds"], vf)
    n = len(obj["seeds"])
    rules = [REFERENCE] + [key for key in report if key != REFERENCE]
    weights = []
    for key in rules:
        keep = ~masks[key][f.split == "val"]
        count, _ = study.base.remaining(vi, keep)
        weights.append(study.base.reweight(val, (keep, count), segments))
    output = {key: {} for key in rules}
    for mode, ds in [("dan", dan), ("full", val)]:
        w = np.asarray(weights)
        if mode == "dan":
            w = w[:, dan.mask]
        d = study.changes(ds, scores)
        deltas = []
        for key, wi in zip(rules, w, strict=True):
            scale = np.array(report[key][mode]["beta"])
            z = d * scale[:, None]
            losses = np.logaddexp(0, z) - ds.y * z
            delta = losses[n:] - losses[:n]
            y = np.average(delta, weights=wi, axis=1)
            np.testing.assert_allclose(y, report[key][mode]["by_seed"], atol=1e-10)
            deltas.append(delta.mean(0))
        intervals = paired_interval(ds.account, w, deltas)
        loo = leave_family(ds, family, w, deltas)
        for i, key in enumerate(rules):
            diff = np.subtract(
                report[key][mode]["by_seed"], report[REFERENCE][mode]["by_seed"]
            )
            retained = (w[i] > 0) & (w[0] == 0)
            lost = (w[i] == 0) & (w[0] > 0)
            m = w[i] * retained
            info = dict(
                diff=float(diff.mean()),
                seeds=diff.tolist(),
                ci95=intervals[i].tolist(),
                loo_min=float(loo[i].min()),
                loo_max=float(loo[i].max()),
                extra_pairs=int(retained.sum()),
                lost_pairs=int(lost.sum()),
                extra_share=float(m.sum() / w[i].sum()),
                extra_gap=float(deltas[i] @ m / m.sum()) if m.sum() else None,
            )
            output[key][mode] = info
    study.dump(
        OUT / f"{label}_contrast.json",
        dict(source=study.digest(source), reference=REFERENCE, rules=output),
    )
    for key, v in output.items():
        row = v["dan"]
        print(
            key,
            *[
                round(x, 6)
                for x in (row["diff"], *row["ci95"], row["loo_max"], v["full"]["diff"])
            ],
            row["extra_pairs"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "label",
        help="early, warm, M, or stage followed by e.g. _01 for interim results",
    )
    parser.add_argument("--evidence", action="store_true")
    args = parser.parse_args()
    audit(args.label, evidence=args.evidence)
