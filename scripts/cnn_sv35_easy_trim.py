"""Compare within-period easy-chart trimming with matched uniform removal. Train/val only."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_exp_filter as study  # noqa: E402

OUT = study.OUT.with_name("easy_trim.json")


def survival(n, k):
    """Probability both endpoints survive k uniform deletions without replacement."""
    return (n - k) * (n - k - 1) / np.maximum(n * (n - 1), 1)


def analyze(part, ref):
    rows, mid, _, digests, far, _ = study.b.load(part)
    assert digests == ref["ha50"]
    seg = pd.factorize(rows.player_id)[0]
    n = np.bincount(seg)
    h = np.bincount(seg, weights=rows.loss.to_numpy(float) < study.b.f.bounds.CAP)
    pairs = (n * (n - 1) - h * (h - 1)) / 2
    rank = study.trim_order(rows)
    acc = -100 * np.expm1(rows.loss.to_numpy(float))
    info = dict(ha50=digests, arms={})
    for q in [0, 1, 2, 5, 10, 15, 20]:
        for method in ["floor", "minimum_one"] if q else ["floor"]:
            k = n * q // 100
            if method == "minimum_one":
                k = np.where(pairs > 0, np.maximum(k, 1), 0)
            keep = rank >= k[seg]
            a, w = study.inventory(rows, seg, keep)
            prob = survival(n, k)
            a["affected"] = int(((pairs > 0) & (k > 0)).sum())
            a["expected_random_pairs"] = float((pairs * prob).sum())
            for key, z in [("mid", mid), ("far", far)]:
                result = study.tail_stats(z, seg, keep, w, acc)
                eligible = seg[z.easy.to_numpy()]
                reverse = z.rev.to_numpy() == 1
                result["expected_random_r"] = float(prob[eligible[reverse]].sum())
                result["expected_random_pairs"] = float(prob[eligible].sum())
                result["unaffected_r"] = int((k[eligible[reverse]] == 0).sum())
                if method == "floor":
                    old = ref["arms"][f"easy{q}" if q else "all"]
                    assert a["pairs"] == old["pairs"]
                    for name, val in old[key].items():
                        np.testing.assert_allclose(val, result[name])
                a[key] = result
            info["arms"][f"{method}{q}"] = a
    return info


if __name__ == "__main__":
    ref = json.loads(study.OUT.read_text())
    OUT.write_text(
        json.dumps({part: analyze(part, ref[part]) for part in ("train", "val")}, indent=2, allow_nan=False)
        + "\n"
    )
