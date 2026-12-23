"""Exact pre-clipping score-space gradient noise for the 4 x up-to-6 training sampler.
Does not estimate parameter-gradient noise. Conditions on fixed, archived student scores.
"""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_train as run, cnn_sv35_oracle_compare as comp  # noqa: E402
from scripts.cnn_sv35_seed_coverage import TrainingSet  # noqa: E402


def moment(data, coeff):
    # Expand each record's squared sum over opponents. Two incident terms
    # require two records if identical, or three if their opponents differ.
    m = len(data.chart)

    def signed(z):
        return np.bincount(data.right, z, minlength=m) - np.bincount(
            data.left, z, minlength=m
        )

    sums = signed(coeff)
    square = np.bincount(data.right, coeff**2, minlength=m) + np.bincount(
        data.left, coeff**2, minlength=m
    )
    n = data.sizes[data.period].astype(float)
    k = np.minimum(6.0, n)
    p2 = k * (k - 1) / (n * (n - 1))
    p3 = p2 * (k - 2) / np.maximum(n - 2, 1.0)
    c = k * (k - 1) / 2
    second = float(np.sum(n / m * ((p2 - p3) * square + p3 * sums**2) / c**2))
    mean = np.bincount(
        data.chart, weights=2 * sums / (n - 1) / m, minlength=len(data.chart_ids)
    )
    return mean, second


def regression(data, residual):
    m = len(data.chart)
    k = np.minimum(6, data.sizes[data.period])
    scale = 2.0 * run.MSE_SCALE
    x = residual[data.chart] * scale
    mean = np.bincount(data.chart, weights=x, minlength=len(residual)) / m
    return mean, float(np.mean(x**2 / k))


def calculate(data, inputs, student):
    scores, _, q, _, counts = inputs
    full = data.full
    yhat = expit(student[full.b] - student[full.a])
    hard = moment(data, yhat - full.y)
    soft = moment(data, yhat - q)
    np.testing.assert_allclose(
        hard[0], full.loss_gradient(student)[1], atol=1.0e-13, rtol=0
    )
    # Include the raw regression gradient and the best-offset diagnostic.
    offset = np.average(student - scores, weights=counts)
    mse = regression(data, student - scores)
    centered = regression(data, student - scores - offset)
    output = []
    for mode, (mu, second) in (
        ("bt", hard),
        ("soft", soft),
        ("mse", mse),
        ("centered", centered),
    ):
        var = (second - mu @ mu) / 4
        if var < -1e-14:
            raise ValueError("negative variance")
        output.append(
            dict(
                target=mode,
                mean_norm=np.linalg.norm(mu),
                variance=var,
                delta_norm=np.linalg.norm(mu - hard[0]),
                cosine=mu @ hard[0] / (np.linalg.norm(mu) * np.linalg.norm(hard[0])),
            )
        )
    return output


def main():
    data = TrainingSet(run.job.p4.load_records("train"))
    inputs, _ = comp.read_teacher(data)
    out = []
    for arm, seed in product(run.ARMS, range(3)):
        path = run.ROOT / str(seed) / arm / "warm"
        result = run.job.read(path / "result.json")
        cfg = result["config"]
        if (cfg["arm"], cfg["seed"], cfg["stage"]) != (
            arm,
            seed,
            "warm",
        ) or not run.job.check(path, cfg):
            raise ValueError("Inconsistent warm checkpoint")
        t = pd.read_csv(
            path / "train_scores.csv", float_precision="round_trip"
        ).set_index("beatmap_id", verify_integrity=True)
        vals = t.loc[data.chart_ids].score.to_numpy()
        for row in calculate(data, inputs, vals):
            out.append(dict(arm=arm, seed=seed, checkpoint=result["state"], **row))
    frame = pd.DataFrame(out)
    frame.to_csv(run.ROOT / "score_noise.csv", index=False)
    print(frame.drop(columns="checkpoint").to_string(index=False))
    var = frame.pivot(index=["arm", "seed"], columns="target", values="variance")
    print("soft / hard trace", var.soft / var.bt)


if __name__ == "__main__":
    main()
