"""Reassemble 900k plans and audit all 3 long and 18 short H60 endpoints."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (  # noqa: E402
    cnn_sv35_opt_divide_summary as prior,
    cnn_sv35_opt_nine as run,
    cnn_sv35_opt_nine_metrics as metrics,
)

audit, job = prior.audit, run.job
OUT = job.ROOT / "nine_summary"


def long_scores(ctx, cv, data, inputs):
    parent = ctx[-1]["seed"]
    path = audit.run.ROOT / "base" / str(parent)
    model, cp, batches, _ = audit.trajectory(ctx, "base", path)
    if job.train.plan_digest(batches) != ctx[-1]["schedule_sha256"]:
        raise ValueError("Unexpected long run schedule")
    model.load_state_dict(cp["model"])
    cfg = dict(
        cp["config"], output="last", trajectory=job.train.digest(path / "latest.pt")
    )
    row = audit.verified(path / "last", cfg, model)
    inputs[f"long/{parent}"] = job.train.digest(path / "last/result.json")
    return audit.old.audit.scores(ctx, cv, data, path / "last", row)


def short_scores(ctx, cv, data, stages, member, rule, inputs, runs):
    """Check the start, both optimizer endpoints and the S -> H60 handoff."""
    model = source = None
    for stage, plan in zip(("warm", "joint"), stages, strict=True):
        path = run.directory(member, rule) / stage
        model = run.divide.split.stage_model(ctx, member, stage, model)
        cfg = run.config(ctx, member, stage, model, plan, source, rule)
        cp = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
        if cp["config"] != cfg:
            raise ValueError(f"Unexpected input or schedule at {path}")
        mult = run.divide.scale(3, rule)
        audit.validate_optimizer(
            cp, job.train.optimizer_for(model, stage), len(plan), cfg["terminal"] * mult
        )
        model.load_state_dict(cp["model"])
        row = audit.verified(path, cfg, model)
        source = job.train.digest(path / "final.pt")
        inputs[f"{rule}/{member}/{stage}"] = job.train.digest(path / "result.json")
        # The three original fixed-peak runs predate the per-step trace.
        if "lr_scale" in cfg:
            prior.trace(path, cfg)
        runs.append(
            dict(
                rule=rule,
                parent=cfg["parent"],
                member=member,
                stage=stage,
                steps=cfg["steps"],
                pairs=cfg["pairs"],
                schedule=cfg["schedule"],
                initial=cfg["start"],
                final=row["state"],
                scale=mult,
                seconds=row["seconds"],
                device=row["runtime"]["gpu"],
            )
        )
        if stage == "warm":
            audit.ctrl.validate_val(cv, path, row)
    return audit.old.audit.scores(ctx, cv, data, path, row)


def check_budget(runs):
    for rule in run.RULES:
        group = runs[runs.rule == rule]
        if (
            len(group) != 18
            or group.initial.nunique() != 18
            or group.final.nunique() != 18
            or group.steps.sum() != 15958
            or group.pairs.sum() != 900076
        ):
            raise ValueError(f"Unexpected budget or shared checkpoints for {rule}")
    index = ["parent", "member", "stage"]
    fixed = runs[runs.rule == "fixed"].set_index(index)
    high = runs[runs.rule == "sqrt"].set_index(index)
    pd.testing.assert_frame_equal(
        fixed[["steps", "pairs", "schedule"]], high[["steps", "pairs", "schedule"]]
    )
    # The joint stage must inherit its own CNN, so only S starts can match exactly.
    np.testing.assert_array_equal(
        fixed.xs("warm", level="stage").initial,
        high.xs("warm", level="stage").initial,
    )


def collect(cv, data):
    scores = {name: [] for name in metrics.PER_PARENT}
    plans, inputs, runs = [], {}, []
    for parent in metrics.PARENTS:
        ctx = job.base.prepare(parent)
        plans.append(ctx[3])
        scores["long"].append(long_scores(ctx, cv, data, inputs))
        for slot, stages in enumerate(run.plans(ctx)):
            member = 3 * parent + slot
            for rule in run.RULES:
                scores[rule].append(
                    short_scores(ctx, cv, data, stages, member, rule, inputs, runs)
                )
        print("Verified parent", parent, flush=True)
    runs = pd.DataFrame(runs)
    check_budget(runs)
    train, val = (
        {name: np.stack([pair[i] for pair in rows]) for name, rows in scores.items()}
        for i in (0, 1)
    )
    return plans, train, val, runs, inputs


def main():
    cv = audit.ctrl.CalibrationCV()
    data = audit.pool.TrainingSet(job.p4.load_records("train"))
    plans, train, val, runs, inputs = collect(cv, data)
    tables = metrics.analyze(cv, data, plans, train, val, OUT)
    runs.to_csv(OUT / "stages.csv", index=False)
    job.train.dump(
        OUT / "inputs.json",
        dict(
            results=inputs,
            script=job.train.digest(__file__),
            metrics=job.train.digest(metrics.__file__),
            fold_seed=cv.fold_seed,
            draws=audit.ctrl.study.DRAWS,
        ),
    )
    print(
        tables["summary"][
            [
                "model",
                "k",
                "train",
                "plan",
                "oof",
                "within_gain",
                "between_gain",
                "oof_mean",
                "score_avg_refit",
            ]
        ].to_string(index=False)
    )
    print(
        tables["contrasts"]
        .query("metric=='oof_mean'")[
            ["model", "reference", "delta", "account_lo", "account_hi", "min", "max"]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
