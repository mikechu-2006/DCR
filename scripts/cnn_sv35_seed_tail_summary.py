"""Audit matched H60 tails and measure single-vs-ensemble train losses and val NLL."""

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_pool_train as pool, cnn_sv35_seed_tail as run  # noqa: E402
from scripts import cnn_sv35_seed_lr_summary as ctrl  # noqa: E402

job, budget, SEEDS = run.job, ctrl.budget, ctrl.SEEDS
OUT = job.ROOT / "tail_summary"
ARMS = ("archive", "prefix", *run.BRANCHES)
PAIRS = (
    ("lower", "reference"),
    ("reference", "archive"),
    ("lower", "prefix"),
    ("reference", "prefix"),
)


def scores(ctx, cv, data, path, row):
    table = pd.read_csv(path / "train_scores.csv", float_precision="round_trip")
    raw = table.set_index("beatmap_id", verify_integrity=True)
    np.testing.assert_array_equal(np.sort(raw.index), data.all_charts)
    np.testing.assert_array_equal(raw.n_frames, [ctx[0].frames[i] for i in raw.index])
    if not np.isfinite(raw.score).all():
        raise ValueError("Bad train scores")
    return raw.loc[data.chart_ids, "score"].to_numpy(), ctrl.validate_val(cv, path, row)


def validate(path, cfg, model, opt):
    if not job.check(path, cfg):
        raise ValueError(f"Incomplete {path}")
    row = job.read(path / "result.json")
    if set(row["files"]) != {"final.pt", "train_scores.csv", "val_scores.csv"}:
        raise ValueError("Unexpected output")
    expected = cfg["origin_steps"] + (
        cfg["fork"] if cfg["arm"] == "prefix" else cfg["steps"]
    )
    for name in ("final.pt", "latest.pt"):
        cp = torch.load(path / name, map_location="cpu", weights_only=True)
        model.load_state_dict(cp["model"])
        if (
            cp["config"] != cfg
            or job.rf.old.state_digest(model) != row["state"]
            or model.od_slope.item() != row["od_slope"]
            or model.local.conv1.weight[:, 12:].count_nonzero()
        ):
            raise ValueError(f"Wrong model at {path}")
    opt.load_state_dict(cp["optimizer"])
    if (
        cp["step"] != cfg["count"]
        or {int(o["step"].item()) for o in opt.state.values()} != {expected}
        or set(opt.state) != {p for p in model.parameters() if p.requires_grad}
        or any(
            not math.isclose(g["lr"], cfg["last"] * g["base_lr"])
            for g in opt.param_groups
        )
    ):
        raise ValueError(f"Invalid optimizer state {path}")
    return row


def matched_plan(stage, seed, train_ids, ctx, plan, cfg):
    warm = job.base.schedules()[seed][0][0]
    base = ctx[3][:warm] if stage == "joint" else ctx[3]
    if len(base) + len(plan) != warm + (1 if stage == "joint" else 2) * cfg["steps"]:
        raise ValueError("Stage length mismatch")
    block = "half" if stage == "joint" else "anneal"
    ref = job.read(ctrl.folder(block, seed) / "result.json")["config"]
    if ref["start"] != cfg["start"] or ref["sha"] != cfg["plan"]:
        raise ValueError("Unexpected historical start or schedule")
    return {
        "seen": pool.objective(base + plan[: cfg["fork"]], train_ids),
        "complete": pool.objective(base + plan, train_ids),
    }


def collect(cv, data, stage):
    scores_train, scores_val, own, manifest = {}, {}, {}, {}
    for seed in SEEDS:
        ctx = job.base.prepare(seed)
        model, opt, plan, cfg = run.prepare(ctx, stage, "cpu")
        own[seed] = matched_plan(stage, seed, data.chart_ids, ctx, plan, cfg)
        folder = run.ROOT / stage / str(seed)
        fork = job.train.digest(folder / "prefix/latest.pt")
        for arm in ARMS:
            if arm == "archive":
                path = ctrl.folder("baseline" if stage == "joint" else "anneal", seed)
                row = job.read(path / "result.json")
                if not job.check(path, row["config"]):
                    raise ValueError("Incomplete reference")
            else:
                path = folder / arm
                expected = run.parameters(
                    cfg, arm, plan, None if arm == "prefix" else fork
                )
                row = validate(path, expected, model, opt)
            scores_train[arm, seed], scores_val[arm, seed] = scores(
                ctx, cv, data, path, row
            )
            manifest[f"{arm}/{seed}"] = dict(
                result=job.train.digest(path / "result.json"),
                fork_sha=row["config"].get("fork_sha"),
                last=row["config"].get("last"),
                optimizer=job.train.digest(path / "latest.pt")
                if arm != "archive"
                else None,
            )
    return scores_train, scores_val, own, manifest


def separate_beta(ds, predictions):
    """Mirror the historical test calibration on validation, without test access."""
    if ds.split != "val":
        raise ValueError("Only fit on validation")
    by_seed = [ds.evaluate(dict(zip(ds.ids, x, strict=True))) for x in predictions]
    beta = np.array([row["beta"] for row in by_seed])
    losses = np.array([row["nll"] for row in by_seed])
    center = (predictions * beta[:, None]).mean(axis=0)
    return dict(
        val_fit_single=losses.mean(),
        val_fit_sd=losses.std(ddof=1),
        val_fit_logit_mean=budget.avg(ds.losses(center, 1.0), ds.weight),
        **{f"val_fit_{s}": losses[s] for s in SEEDS},
        **{f"val_beta_{s}": beta[s] for s in SEEDS},
    )


def evaluate(cv, data, arms, train, val, own, comparisons):
    details, validation, values = [], [], {}
    for arm in arms:
        x = np.stack([train[arm, i] for i in SEEDS])
        center = x.mean(0)
        avg = data.full.loss_gradient(center)
        for i in SEEDS:
            split = "seen" if arm == "prefix" else "complete"
            other = np.delete(x, i, axis=0).mean(0)
            for level, obj in (("train", data.full), ("own", own[i][split])):
                details.append(
                    dict(
                        arm=arm,
                        seed=i,
                        level=level,
                        **pool.compare(
                            obj, x[i], center, other, avg if level == "train" else None
                        ),
                    )
                )
        predictions = np.stack([val[arm, i] for i in SEEDS])
        metrics, _ = budget.val_row(cv, predictions)
        metrics["refit_gain"] = metrics["oof"] - metrics["score_avg_refit"]
        values[arm] = metrics
        validation.append(
            dict(
                model=arm,
                **separate_beta(cv.val, predictions),
                **{k: budget.avg(v, cv.val.weight) for k, v in metrics.items()},
            )
        )
    train_frame = pd.DataFrame(details)
    summary = (
        train_frame.groupby(["arm", "level"], sort=False)[
            ["single", "mean", "gain", "loo", "gain_loo", "d_start"]
        ]
        .mean()
        .reset_index()
    )
    effects = ctrl.contrasts(cv, values, arms, comparisons)
    return dict(
        details=train_frame,
        train=summary,
        validation=pd.DataFrame(validation),
        contrasts=effects,
    )


def write(dest, tables, manifest):
    dest.mkdir(exist_ok=True, parents=True)
    # The unit is a fresh training run. Retain the three values beside their sample SD.
    val = tables["validation"]
    cols = [f"oof_{s}" for s in SEEDS]
    np.testing.assert_allclose(val[cols].mean(axis=1), val.oof, atol=1e-12, rtol=0)
    val["single_sd"] = val[cols].std(axis=1, ddof=1)
    for name, table in tables.items():
        table.to_csv(dest / (name + ".csv"), index=False)
    job.train.dump(dest / "inputs.json", manifest)
    print(dest)
    print(
        tables["train"][["arm", "level", "single", "mean", "gain"]]
        .round(7)
        .to_string(index=False)
    )
    print(
        tables["validation"][
            ["model", "oof", "oof_mean", "shape_var", "oof_0", "oof_1", "oof_2"]
        ]
        .round(7)
        .to_string(index=False)
    )
    print(tables["contrasts"].query("metric=='oof'").round(7).to_string(index=False))


def main():
    cv = ctrl.CalibrationCV()
    data = pool.TrainingSet(job.p4.load_records("train"))
    for stage in run.FLOORS:
        x, v, own, log = collect(cv, data, stage)
        tables = evaluate(cv, data, ARMS, x, v, own, PAIRS)
        write(OUT / stage, tables, log)


if __name__ == "__main__":
    main()
