"""Can a single refitted scale explain the full training loss differences?"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_archive as archive, cnn_sv35_oracle_compare as comp  # noqa: E402


def main():
    out = comp.output_path("extended")
    data = comp.ctrl.coverage.TrainingSet(comp.job.p4.load_records("train"))
    f = data.full
    baseline = pd.read_csv(out / "archive.csv").assign(model="bt_archive")
    details = pd.read_csv(out / "details.csv")
    rows = []
    for row in pd.concat([baseline, details]).itertuples():
        path = (
            archive.ROOT / str(row.seed)
            if row.model == "bt_archive"
            else (comp.ROOT / str(row.seed) / row.arm / row.stage)
        )
        report = comp.job.read(path / "result.json")
        if not comp.job.check(path, report["config"]):
            raise ValueError("Inconsistent scores")
        t = pd.read_csv(path / "train_scores.csv", float_precision="round_trip")
        x = (
            t.set_index("beatmap_id", verify_integrity=True)
            .score.loc[data.chart_ids]
            .to_numpy()
        )
        z = x[f.b] - x[f.a]
        beta = brentq(lambda b: np.dot(f.weight * z, expit(b * z) - f.y), 0.0, 4.0)
        fixed = f.loss_gradient(x)[0]
        np.testing.assert_allclose(fixed, row.train, atol=1e-11, rtol=0)
        best = f.loss_gradient(beta * x)[0]
        if best > fixed + 1e-12:
            raise ValueError("Invalid scale fit")
        rows.append(
            dict(model=row.model, seed=row.seed, beta=beta, fixed=fixed, refit=best)
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "train_scale.csv", index=False)
    print(frame.groupby("model")[["beta", "fixed", "refit"]].mean().to_string())


if __name__ == "__main__":
    main()
