"""Where do the remaining native SV gains occur? Freeze each parent subset's beta."""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv_evidence as ev  # noqa: E402

s = ev.study
OUT = s.OUT


def audit(label):
    meta = json.loads((OUT / f"{label}_details.json").read_text())
    evid = json.loads((OUT / f"{label}_evidence.json").read_text())
    f = s.features()
    masks = ev.evidence(f)
    old = s.candidates(f)
    masks["old_0.35"] = old["old_0.35"]
    vf = f[f.split == "val"]
    val = s.base.validation_set(s.base.development_rows(with_train=True))
    assert list(vf.index) == val.ids
    vi, segments, ds, _ = s.base.comparisons(val, vf, {})
    score = s.native_scores(meta["model"], meta["seeds"], vf)
    n = score.shape[1]
    d = s.changes(ds, score)
    flat = ((vf.pulses <= 1) & (vf.sv_range == 0)).to_numpy()
    masks = {k: v[f.split == "val"] for k, v in masks.items()}
    both_flat = flat[ds.ia] & flat[ds.ib]

    def involved(mark):
        return mark[ds.ia] | mark[ds.ib]

    def maximum(column):
        v = vf[column].to_numpy()
        return np.maximum(v[ds.ia], v[ds.ib])

    movement = maximum("motion_dense")
    # Assign each pair to the highest available motion group.
    bins = {"flat": both_flat, "other_below_.1": ~both_flat & (movement < 0.1)}
    for a, b in zip((0.1, 0.2, 0.3, 0.4, 0.5), (0.2, 0.3, 0.4, 0.5, np.inf)):
        bins[f"motion_{a:g}_{b:g}"] = (movement >= a) & (movement < b)
    assert np.all(sum(map(lambda z: z.astype(int), bins.values())) == 1)
    groups = {
        **bins,
        "all": np.ones_like(both_flat),
        "not_flat": ~both_flat,
        "no_big_changes": maximum("big_changes") == 0,
        "old_only": involved(masks["old_0.35"]),
        "F4_only": involved(masks["active_4"]),
        "D4_only": involved(masks["motion_only"]),
    }
    output = []
    for parent in (
        "none",
        "active_4",
        "motion_only",
        "motion_or_repeat",
        "motion_or_repeat_or_supported",
        "content_only",
        "hybrid_motion50_twin",
        "hybrid_repeat50_twin",
        "old_0.35",
    ):
        report = (meta if parent == "old_0.35" else evid)["rules"][parent]["dan"]
        keep = ~masks[parent]
        count, _ = s.base.remaining(vi, keep)
        w = s.base.reweight(val, (keep, count), segments)[ds.mask]
        z = np.asarray(report["beta"])[:, None] * d
        loss = np.logaddexp(0, z) - ds.y * z
        by_seed = loss[n:] - loss[:n]
        gap = by_seed.mean(axis=0)
        np.testing.assert_allclose(
            np.average(gap, weights=w), report["gap"], atol=1e-10
        )
        for name, mask in groups.items():
            weight = w * mask
            if weight.sum() == 0:
                continue
            per_seed = by_seed @ weight / weight.sum()
            output.append(
                dict(
                    parent=parent,
                    group=name,
                    pairs=int((weight > 0).sum()),
                    share=weight.sum() / w.sum(),
                    gap=per_seed.mean(),
                    contrib=gap @ weight / w.sum(),
                    minimum=per_seed.min(),
                    maximum=per_seed.max(),
                )
            )
    rows = pd.DataFrame(output)
    rows.to_csv(OUT / f"{label}_residual.csv", index=False)
    print(
        rows[rows.parent.isin(["motion_only", "active_4"])]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    audit(parser.parse_args().label)
