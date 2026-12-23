"""Verify training artifacts independently on CPU. No access to test outcomes."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (  # noqa: E402
    cnn_sv35_opt_metrics as metrics,
    cnn_sv35_opt_short as short,
    cnn_sv35_opt_train as run,
    cnn_sv35_opt_wide_run as wide,
    cnn_sv35_seed_split_summary as old,
)

job, ctrl, pool = run.job, metrics.ctrl, old.audit.pool
OUT = job.ROOT / "opt_summary"
SEEDS = (0, 1, 2)
PRIMARY = ("base_ema", "base_swa", "zero_last", "strong_last", "flat_swa", "wide_last")


def verified(path, cfg, model):
    if not job.check(path, cfg):
        raise ValueError(f"Missing endpoint {path}")
    row = job.read(path / "result.json")
    cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
    if (
        cp["config"] != cfg
        or model.state_dict().keys() != cp["model"].keys()
        or any(
            not torch.equal(v, cp["model"][k]) for k, v in model.state_dict().items()
        )
        or row["state"] != job.rf.old.state_digest(model)
        or model.local.conv1.weight[:, 12:].count_nonzero()
        or row["od_slope"] != model.od_slope.item()
    ):
        raise ValueError(f"Final model or suppressed inputs disagree at {path}")
    return row


def validate_optimizer(cp, opt, steps, rate):
    if cp["step"] != steps:
        raise ValueError("Wrong final step")
    spec = [(g["base_lr"], g["weight_decay"]) for g in opt.param_groups]
    opt.load_state_dict(cp["optimizer"])
    if (
        set(opt.state)
        != {p for g in opt.param_groups for p in g["params"] if p.requires_grad}
        or {int(v["step"].item()) for v in opt.state.values()} != {steps}
        or any(
            not math.isclose(g["lr"], rate * lr)
            or g["base_lr"] != lr
            or g["weight_decay"] != wd
            for (lr, wd), g in zip(spec, opt.param_groups, strict=True)
        )
    ):
        raise ValueError("Wrong optimizer groups, step or terminal rate")


def state_for(cp, model, kind):
    if kind == "last":
        return cp["model"]
    averaged = cp["averages"][kind]
    if averaged.keys() != dict(model.named_parameters()).keys():
        raise ValueError("Missing or unexpected averaged parameters")
    return {**cp["model"], **averaged}


def trajectory(ctx, arm, path):
    if arm == "wide":
        model, opt, plan, meta = wide.prepare(ctx, path, "cpu", train=False)
        warm, check, budget = wide.width.plans(ctx, 128)
        if budget != meta["budget"] or job.train.plan_digest(
            check
        ) != job.train.plan_digest(plan):
            raise ValueError("Widened budget mismatch")
    else:
        model, opt, plan, meta = run.narrow(ctx, arm, "cpu")
        warm, check, budget = wide.width.plans(ctx, 96)
        if job.train.plan_digest(warm + plan) != ctx[-1]["schedule_sha256"] or len(
            check
        ) != len(plan):
            raise ValueError("Original batch schedule changed")
    run.set_decay(opt, run.DECAYS[arm])
    cfg = run.configuration(ctx, arm, model, plan, meta)
    cp = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
    if cp["config"] != cfg or cfg["parameters"] != budget["params"]:
        raise ValueError(f"Wrong trajectory {path}")
    n = len(plan)
    validate_optimizer(cp, opt, n, 0.1 if arm == "flat" else 0.01)
    if set(cp["averages"]) != {"swa", "ema"}:
        raise ValueError("Averages missing")
    lr = [run.schedule(arm, i, n) for i in range(1, n + 1)]
    rates = {
        f"shrink_{k}": math.prod(1.0 - s * peak * cfg["decay"] for s in lr)
        for k, peak in (("cnn", 1e-4), ("other", 3e-4))
    }
    details = dict(
        arm=arm,
        seed=cfg["seed"],
        params=cfg["parameters"],
        warm_pairs=cfg["warm_pairs"],
        joint_pairs=cfg["pairs"],
        warm_steps=cfg["warm_steps"],
        joint_steps=n,
        executed_joint_steps=n - cfg["offset"],
        joint_seconds=cp["seconds"],
        peta_flops=budget["flops"] / 1e15,
        ratio=budget["ratio"],
        decay=cfg["decay"],
        ema_half_life=cfg["average"]["half_life"],
        **rates,
    )
    return model, cp, warm + plan, details


def collect(ctx, cv, data, arms, inputs, costs, deltas):
    train, val = {}, {}
    seed = ctx[-1]["seed"]
    full_plan = pool.objective(ctx[3], data.chart_ids)
    for arm in arms:
        path = run.ROOT / arm / str(seed)
        model, cp, plan, detail = trajectory(ctx, arm, path)
        sha = job.train.digest(path / "latest.pt")
        actual = full_plan if arm != "wide" else pool.objective(plan, data.chart_ids)
        for kind in run.OUTPUTS:
            name = f"{arm}_{kind}"
            model.load_state_dict(state_for(cp, model, kind))
            cfg = dict(cp["config"], output=kind, trajectory=sha)
            row = verified(path / kind, cfg, model)
            x, v = old.audit.scores(ctx, cv, data, path / kind, row)
            train[name], val[name] = x, v
            detail[kind + "_eval_seconds"] = row["seconds"]
            inputs[f"{name}/{seed}"] = job.train.digest(path / kind / "result.json")
            center = train[arm + "_last"]
            deltas.append(
                dict(
                    model=name,
                    seed=seed,
                    plan=actual.loss_gradient(x)[0],
                    common=full_plan.loss_gradient(x)[0],
                    od=model.od_slope.item(),
                    mean_abs_shift=float(
                        np.mean(np.abs((x - x.mean()) - (center - center.mean())))
                    ),
                    l2=float(
                        torch.stack(
                            [
                                torch.sum(
                                    (p.detach().double() - cp["model"][k].double()) ** 2
                                )
                                for k, p in model.named_parameters()
                            ]
                        )
                        .sum()
                        .sqrt()
                    ),
                )
            )
        costs.append(detail)
    # Separate rerun drift from a paired weight intervention.
    for arm in ("lower", "reference"):
        path = run.tail.ROOT / "joint" / str(seed) / arm
        cfg = job.read(path / "result.json")["config"]
        key = f"{arm}/{seed}"
        sha = job.train.digest(path / "result.json")
        if (
            job.read(old.audit.OUT / "joint" / "inputs.json")[key]["result"] != sha
            or cfg["schedule"] != ctx[-1]["schedule_sha256"]
            or not job.check(path, cfg)
        ):
            raise ValueError(f"Old result mismatch {path}")
        row = job.read(path / "result.json")
        train[arm], val[arm] = old.audit.scores(ctx, cv, data, path, row)
        inputs[key] = sha
    return train, val


def short_scores(ctx, cv, data, inputs):
    validation, train = [], []
    warm_states = []
    for member, stages in enumerate(old.verify_budget(ctx)):
        model = source = None
        for stage, plan in zip(("warm", "joint"), stages, strict=True):
            path = short.ROOT / str(member) / stage
            model = short.split.stage_model(ctx, member, stage, model)
            cfg = short.config(ctx, member, stage, model, plan, source)
            latest = torch.load(
                path / "latest.pt", map_location="cpu", weights_only=True
            )
            if latest["config"] != cfg:
                raise ValueError(f"Wrong short-run configuration {path}")
            model.load_state_dict(latest["model"])
            validate_optimizer(
                latest,
                job.train.optimizer_for(model, stage),
                len(plan),
                cfg["terminal"],
            )
            row = verified(path, cfg, model)
            inputs[f"short/{member}/{stage}"] = job.train.digest(path / "result.json")
            source = job.train.digest(path / "final.pt")
            if stage == "warm":
                ctrl.validate_val(cv, path, row)
                warm_states.append(row["state"])
            else:
                x, v = old.audit.scores(ctx, cv, data, path, row)
                train.append(x)
                validation.append(v)
    if len(set(warm_states)) != 3:
        raise ValueError("Shared S detected")
    return np.stack(train), np.stack(validation)


def comparisons(names):
    pairs = [(name, "base_last") for name in names if name != "base_last"]
    for arm in run.DECAYS:
        if arm != "base" and arm + "_last" in names:
            for k in ("swa", "ema"):
                pairs.extend(
                    [(arm + "_" + k, arm + "_last"), (arm + "_" + k, "base_" + k)]
                )
    return pairs


def decision(row):
    wins = sum(row[f"oof_delta_{i}"] < 0 for i in SEEDS)
    return (
        row["delta"] <= -0.0005
        and wins >= 2
        and row["account_hi"] < 0
        and row["max"] < 0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", nargs="+", choices=tuple(run.DECAYS))
    args = parser.parse_args()
    arms = tuple(args.partial or run.DECAYS)
    if "base" not in arms or len(arms) != len(set(arms)):
        raise ValueError("Need base and distinct arms")
    dest = OUT / ("preview_" + "_".join(arms)) if args.partial else OUT
    dest.mkdir(exist_ok=True, parents=True)
    cv = ctrl.CalibrationCV()
    data = pool.TrainingSet(job.p4.load_records("train"))
    records, inputs, costs, deltas = [], {}, [], []
    split_val = None
    for seed in SEEDS:
        ctx = job.base.prepare(seed)
        records.append(collect(ctx, cv, data, arms, inputs, costs, deltas))
        if seed == 0 and not args.partial:
            control = pool.objective(ctx[3], data.chart_ids)
            small, split_val = short_scores(ctx, cv, data, inputs)
            previous = {}
            groups = [
                ("10pct", *old.short_runs(ctx, cv, data, previous)[:2]),
                ("1pct", small, split_val),
            ]
            inputs.update({f"archive_split/{k}": sha for k, sha in previous.items()})
            rows = []
            for name, x, y in groups:
                scores, _ = ctrl.budget.val_row(cv, y)
                rows.append(
                    dict(
                        floor=name,
                        train=data.full.loss_gradient(x.mean(0))[0],
                        plan=control.loss_gradient(x.mean(0))[0],
                        **{
                            k: ctrl.budget.avg(a, cv.val.weight)
                            for k, a in scores.items()
                        },
                    )
                )
            pd.DataFrame(rows).to_csv(dest / "short.csv", index=False)
        print("Verified", seed, arms, flush=True)
    train, val = (
        {k: np.stack([r[i][k] for r in records]) for k in records[0][i]} for i in (0, 1)
    )
    tables = metrics.analyze(
        cv,
        data,
        train,
        val,
        dest,
        comparisons(train),
        split_val=split_val,
    )
    effects = tables["contrasts"]
    prim = effects[
        (effects.reference == "base_last") & effects.model.isin(PRIMARY)
    ].copy()
    prim["passes"] = prim.apply(decision, axis=1)
    prim.to_csv(dest / "primary.csv", index=False)
    pd.DataFrame(costs).to_csv(dest / "budget.csv", index=False)
    pd.DataFrame(deltas).to_csv(dest / "plans.csv", index=False)
    job.train.dump(
        dest / "inputs.json",
        dict(
            results=inputs,
            script=job.train.digest(__file__),
            metrics=job.train.digest(metrics.__file__),
            fold_seed=cv.fold_seed,
            draws=ctrl.study.DRAWS,
        ),
    )
    print(
        tables["summary"][["model", "train", "oof", "single_sd", "oof_mean"]]
        .round(7)
        .to_string(index=False)
    )
    print(
        prim[["model", "delta", "account_lo", "account_hi", "max", "passes"]]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
