"""Re-score the archived M 300k weights on full train and val. No training."""

import argparse
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_train as run  # noqa: E402

job = run.job
ROOT = run.ROOT.with_name("oracle_m300_reference")


def load(ctx, seed):
    path = job.base.OUTPUT / str(seed) / "M"
    model, cfg = job.base.initialize(ctx, "M", "joint")
    state, source = job.rf.load_checkpoint(path, cfg)
    model.load_state_dict(state)
    spec = dict(
        config=cfg,
        checkpoint=source["checkpoint_sha256"],
        script=job.train.digest(__file__),
    )
    return model, spec, source["val_scores_sha256"]


def export(seed, regenerated):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    if regenerated:
        from scripts.cnn_sv35_seed_host import RegeneratedCache

        with patch.object(job.p4, "ChartCache", RegeneratedCache):
            ctx = job.base.prepare(seed)
    else:
        ctx = job.base.prepare(seed)
    model, spec, sha = load(ctx, seed)
    folder = ROOT / str(seed)
    with job.lock(folder):
        if not job.check(folder, spec):
            job.finish(
                ctx,
                model.to(job.DEVICE),
                folder,
                spec,
                time.monotonic(),
                {},
                save_model=False,
            )
        if job.train.digest(folder / "val_scores.csv") != sha:
            raise ValueError("Archive validation outputs changed")


def analyze():
    import numpy as np
    import pandas as pd
    from scripts import cnn_sv35_oracle_compare as comp

    ctrl = comp.ctrl
    cv = ctrl.CalibrationCV()
    data = ctrl.coverage.TrainingSet(job.p4.load_records("train"))
    inputs, _ = comp.read_teacher(data)
    result, scores, reference = [], [], []
    out = comp.output_path("extended")
    for seed in comp.SEEDS:
        ctx = job.base.prepare(seed)
        model, spec, sha = load(ctx, seed)
        path = ROOT / str(seed)
        x, v, meta = comp.read_endpoint(ctx[0], cv, data, path)
        if (
            not job.check(path, spec)
            or meta["files"]["val_scores.csv"] != sha
            or job.rf.old.state_digest(model) != meta["state"]
        ):
            raise ValueError("Archive re-score mismatch")
        stats, _ = comp.fit_metrics(data.full, inputs, x)
        result.append(
            dict(
                seed=seed,
                checkpoint=spec["checkpoint"],
                pairs=spec["config"]["views"],
                **stats,
            )
        )
        reference.append(v)
        scores.append(
            comp.read_endpoint(
                ctx[0], cv, data, run.ROOT / str(seed) / "soft" / "continue"
            )[1]
        )
    metrics, _ = ctrl.budget.val_row(cv, np.stack(reference))
    alt, _ = ctrl.budget.val_row(cv, np.stack(scores))
    for row in result:
        for key in ("raw", "oof"):
            row[key] = comp.avg(metrics[f"{key}_{row['seed']}"], cv.val.weight)
    frame = pd.DataFrame(result).set_index("seed")
    other = (
        pd.read_csv(out / "details.csv")
        .query("model=='soft_continue'")
        .set_index("seed")
    )
    for key in ("train", "oof", "raw"):
        frame["soft_minus_" + key] = other[key] - frame[key]
    delta = alt["oof"] - metrics["oof"]
    np.testing.assert_allclose(
        comp.avg(delta, cv.val.weight), frame.soft_minus_oof.mean(), atol=1e-12, rtol=0
    )
    ci = comp.study.account_intervals(
        cv.val.account,
        cv.val.weight,
        {"soft": alt["oof"], "bt": metrics["oof"]},
        [("soft", "bt")],
        comp.study.DRAWS,
    )["soft-bt"]
    frame.to_csv(out / "archive.csv")
    job.train.dump(
        out / "archive_contrast.json",
        dict(
            delta=frame.soft_minus_oof.mean(),
            account_lo=float(ci[0]),
            account_hi=float(ci[1]),
        ),
    )
    print(frame.drop(columns="checkpoint").to_string(), ci)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=int, choices=range(3))
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    if args.export is None:
        analyze()
    else:
        export(args.export, args.regenerated)
