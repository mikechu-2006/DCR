"""Check the same-area linear H60 trial against the original paired cosine runs."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_linear as run  # noqa: E402
from scripts import cnn_sv35_seed_scheduler_summary as summary  # noqa: E402

job, ctrl = run.job, summary.ctrl
OUT = job.ROOT / "linear_summary"


def verify(n):
    warm = round(0.05 * n)
    a = np.array([run.rate(i, n) for i in range(n)])
    b = np.array([run.original(i, n) for i in range(n)])
    np.testing.assert_array_equal(a[:warm], b[:warm])
    np.testing.assert_allclose(a[warm - 1 :], np.linspace(1, 0.1, n - warm + 1))
    np.testing.assert_allclose(a.sum(), b.sum(), atol=1e-10, rtol=0)
    if not (a[n // 4] < b[n // 4] and a[3 * n // 4] > b[3 * n // 4]):
        raise ValueError("Wrong schedule shape")


def main():
    cv = summary.cal.CalibrationCV()
    data = summary.budget.coverage.TrainingSet(job.p4.load_records("train"))
    masks = summary.run.regions(cv.val)
    val, training, fingerprints = {}, {}, {}
    for s in range(3):
        ctx = job.base.prepare(s)
        model, plan, cfg = run.setup(ctx)
        verify(len(plan))
        archive = job.base.OUTPUT / str(s) / "H60"
        folder = run.ROOT / str(s)
        row = ctrl.validate_manifest(folder, cfg)
        ref = job.read(archive / "config.json")
        if (
            ref["warm_sha256"] != cfg["warm"]
            or ref["schedule_sha256"] != ctx[-1]["schedule_sha256"]
            or cfg["sha"]
            != job.read(ctrl.folder("half", s) / "result.json")["config"]["sha"]
        ):
            raise ValueError("Mismatched reference schedule")
        saved = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        if (
            saved["config"] != cfg
            or job.rf.old.state_digest(model) != row["state"]
            or model.local.conv1.weight[:, 12:].count_nonzero()
        ):
            raise ValueError("Wrong linear endpoint")
        for name, path in (("linear", folder), ("cosine", ctrl.folder("baseline", s))):
            info = job.read(path / "result.json")
            if not job.check(path, info["config"]):
                raise ValueError("Missing results")
            if name == "cosine" and (
                info["files"]["val_scores.csv"]
                != ctrl.digest(archive / "val_scores.csv")
                or info["config"]["checkpoint"] != ctrl.digest(archive / "final.pt")
            ):
                raise ValueError("Unexpected baseline predictions")
            val[name, s] = ctrl.validate_val(cv, path, info)
            x = pd.read_csv(path / "train_scores.csv", float_precision="round_trip")
            raw = x.set_index("beatmap_id", verify_integrity=True).score
            np.testing.assert_array_equal(
                x.n_frames, [ctx[0].frames[i] for i in x.beatmap_id]
            )
            if set(data.all_charts) != set(raw.index) or not np.isfinite(raw).all():
                raise ValueError("Incomplete training scores")
            training[name, s] = raw.loc[data.chart_ids].to_numpy()
            fingerprints[f"{name}/{s}"] = ctrl.digest(path / "result.json")
    with (
        patch.object(summary, "ARMS", ("cosine", "linear")),
        patch.object(summary, "PAIRS", (("linear", "cosine"),)),
    ):
        table, effects = summary.validation(cv, masks, val)
        train = summary.training(data, training)
    OUT.mkdir(exist_ok=True, parents=True)
    table.to_csv(OUT / "validation.csv", index=False)
    effects.to_csv(OUT / "contrasts.csv", index=False)
    train.to_csv(OUT / "train.csv", index=False)
    job.train.dump(OUT / "report.json", fingerprints)
    print(train.groupby("model").nll.mean())
    print(table[["split", "model", "oof", "oof_mean", "oof_gain", "shape_var", "raw"]])
    print(effects.query("metric=='oof'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
