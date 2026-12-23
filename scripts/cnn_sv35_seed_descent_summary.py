"""Recompute finite single-model steps from predictions and check the original endpoint."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_seed_descent as probe,
    cnn_sv35_seed_tail_summary as summary,
)  # noqa: E402

job = summary.job


def main():
    cv = summary.ctrl.CalibrationCV()
    data = summary.pool.TrainingSet(job.p4.load_records("train"))
    arms = ("archive", *probe.LENGTHS)
    train, val, own, manifest = {}, {}, {}, {}
    for seed in summary.SEEDS:
        ctx = job.base.prepare(seed)
        _, _, plan, cfg = summary.run.prepare(ctx, "extension", "cpu")
        own[seed] = summary.matched_plan(
            "extension", seed, data.chart_ids, ctx, plan, cfg
        )
        path = probe.ROOT / str(seed)
        original = probe.lr.ROOT / str(seed) / "anneal"
        ref = job.read(original / "result.json")
        info = job.read(path / "measured.json")
        stats = info["stats"]
        if (
            info["script"] != job.train.digest(probe.__file__)
            or info["gradient_code"] != job.train.digest(probe.f.__file__)
            or info["checkpoint"] != job.train.digest(original / "final.pt")
            or info["seed"] != seed
            or stats["max_replay"] != 0
            or stats["pairs"] != len(data.full.y)
            or not job.check(original, ref["config"])
        ):
            raise ValueError("Unmatched base model or training data")
        train["archive", seed], val["archive", seed] = summary.scores(
            ctx, cv, data, original, ref
        )
        before = data.full.loss_gradient(train["archive", seed])[0]
        np.testing.assert_allclose(before, stats["nll"], rtol=0, atol=1e-9)
        for arm, length in probe.LENGTHS.items():
            obs = info["probes"][arm]
            for name in ("train_scores.csv", "val_scores.csv"):
                if obs["files"][name] != job.train.digest(path / arm / name):
                    raise ValueError("Wrong export")
            np.testing.assert_allclose(obs["norm"], length, rtol=0.001)
            np.testing.assert_allclose(
                obs["linear"], -length * stats["grad_norm"], rtol=0.001
            )
            t = pd.read_csv(
                path / arm / "train_scores.csv", float_precision="round_trip"
            ).set_index("beatmap_id", verify_integrity=True)
            np.testing.assert_array_equal(np.sort(t.index), data.all_charts)
            np.testing.assert_array_equal(
                t.n_frames, [ctx[0].frames[i] for i in t.index]
            )
            x = t.loc[data.chart_ids, "score"].to_numpy()
            after = data.full.loss_gradient(x)[0]
            np.testing.assert_allclose(
                [after, after - before], [obs["nll"], obs["change"]], rtol=0, atol=1e-9
            )
            train[arm, seed] = x
            val[arm, seed] = cv.read_scores(path / arm / "val_scores.csv")
        manifest[seed] = info
    tables = summary.evaluate(
        cv, data, arms, train, val, own, [(a, "archive") for a in probe.LENGTHS]
    )
    summary.write(job.ROOT / "descent_summary", tables, manifest)


if __name__ == "__main__":
    main()
