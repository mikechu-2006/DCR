"""Verify all members and decompose the validation loss at equal total budget."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (  # noqa: E402
    cnn_sv35_opt_divide as run,
    cnn_sv35_opt_divide_metrics as stats,
    cnn_sv35_opt_summary as audit,
)

job = run.job
OUT = job.ROOT / "divide_summary"


@torch.no_grad()
def displacement(module, final, prefix):
    """Net distance in parameter space, excluding buffers and the OD head."""
    squared = [
        (p.double() - final[prefix + name].double()).square().sum()
        for name, p in module.named_parameters()
    ]
    return torch.stack(squared).sum().sqrt().item()


def phase_metrics(ctx, cv, k, rule, joint_scores, parent_od):
    """Read already verified endpoints and reconstruct each stage's own start."""
    warm, distances = [], []
    for member in range(k):
        if k == 1:
            path = job.base.OUTPUT / "0/S/warm"
            model, cfg = job.base.initialize(ctx, "S", "warm")
            s, _ = job.rf.load_checkpoint(path, cfg)
            end = audit.run.ROOT / "base/0/last"
        else:
            root = (
                run.short.ROOT if k == 3 and rule == "fixed" else run.directory(k, rule)
            ) / str(member)
            path, end = root / "warm", root / "joint"
            model = run.split.stage_model(ctx, member, "warm")
            s = torch.load(path / "final.pt", map_location="cpu", weights_only=True)[
                "model"
            ]
        warm.append(cv.read_scores(path / "val_scores.csv"))
        before = displacement(model.local, s, "local.")
        model.load_state_dict(s)
        joint = run.split.stage_model(ctx, member, "joint", model)
        h = torch.load(end / "final.pt", map_location="cpu", weights_only=True)["model"]
        distances.append(
            dict(
                member=member,
                k=k,
                rule=rule,
                warm_cnn_l2=before,
                joint_cnn_l2=displacement(joint.local, h, "local."),
                joint_attention_l2=displacement(joint.attention, h, "attention."),
                warm_od=s["od_slope"].item(),
                joint_od=h["od_slope"].item(),
            )
        )
    values, members, *_ = stats._validation(cv, np.stack(warm))
    for row, member in zip(distances, members, strict=True):
        row["warm_oof"] = member["oof"]
    # A diagnostic only: borrow the slope learned by the full 300k model.
    # OD enters scores additively, so no new network inference is needed.
    scale = ctx[-1]["scaler"]
    od = job.p4.chart_table().loc[cv.val.ids].od.to_numpy()
    z = ((od - scale["mean"]) / scale["std"]).astype(np.float32)
    slopes = np.array([row["joint_od"] for row in distances])
    adjusted = joint_scores + (parent_od - slopes[:, None]) * z
    cf = stats._validation(cv, adjusted)[0]["oof_mean"]
    return distances, dict(
        k=k,
        rule=rule,
        warm_oof=stats.avg(values["oof"], cv.val.weight),
        warm_oof_mean=stats.avg(values["oof_mean"], cv.val.weight),
        parent_od_refit=stats.avg(cf, cv.val.weight),
    )


def trace(path, cfg):
    stage, n, k, rule = cfg["stage"], cfg["steps"], cfg["members"], cfg["rule"]
    info = job.read(path / "diagnostic.json")
    if info != {
        "updates": job.train.digest(path / "updates.csv"),
        "result": job.train.digest(path / "result.json"),
    }:
        raise ValueError(f"Corrupt trace {path}")
    mat = np.loadtxt(path / "updates.csv", delimiter=",", ndmin=2)
    if mat.shape != (n, 4) or not np.isfinite(mat).all() or np.min(mat[:, 2:]) < 0:
        raise ValueError("Missing or invalid updates")
    np.testing.assert_array_equal(mat[:, 0], np.arange(1, n + 1))
    expected = [run.rate(stage, i, n, k, rule) for i in range(n)]
    np.testing.assert_allclose(mat[:, 1], expected, rtol=1e-12, atol=0)
    return dict(
        k=k,
        stage=stage,
        rule=rule,
        member=cfg["seed"],
        steps=n,
        pairs=cfg["pairs"],
        peak=mat[:, 1].max(),
        sum_squared_rates=mat[:, 1] @ mat[:, 1],
        clips=int(np.sum(mat[:, 3] > 1)),
        grad_max=mat[:, 3].max(),
        grad_median=np.median(mat[:, 3]),
        grad_p90=np.quantile(mat[:, 3], 0.9),
        online_nll=mat[:, 2].mean(),
        source=info["result"],
        trace=info["updates"],
    )


def collect(ctx, cv, data, k, rule):
    splits = run.partition(ctx, k)
    train, val, details = [], [], []
    for member, stages in enumerate(splits):
        model = source = None
        for stage, plan in zip(("warm", "joint"), stages, strict=True):
            path = run.directory(k, rule) / str(member) / stage
            model = run.split.stage_model(ctx, member, stage, model)
            cfg = run.config(ctx, k, member, stage, model, plan, source, rule)
            cp = torch.load(path / "latest.pt", map_location="cpu", weights_only=True)
            if cp["config"] != cfg:
                raise ValueError(f"Unexpected start or plan {path}")
            audit.validate_optimizer(
                cp,
                job.train.optimizer_for(model, stage),
                len(plan),
                cfg["terminal"] * cfg["lr_scale"],
            )
            model.load_state_dict(cp["model"])
            row = audit.verified(path, cfg, model)
            source = job.train.digest(path / "final.pt")
            details.append(
                dict(
                    **trace(path, cfg),
                    seconds=row["seconds"],
                    start=cfg["start"],
                    end=row["state"],
                )
            )
            if stage == "warm":
                audit.ctrl.validate_val(cv, path, row)
            else:
                x, v = audit.old.audit.scores(ctx, cv, data, path, row)
                train.append(x)
                val.append(v)
    details = pd.DataFrame(details)
    if (
        details.steps.sum() != len(ctx[3])
        or details.pairs.sum() != 300016
        or details.start.nunique() != 2 * k
        or details.end.nunique() != 2 * k
    ):
        raise ValueError("Wrong total training budget or shared weights")
    return np.stack(train), np.stack(val), details


def single(ctx, cv, data):
    path = audit.run.ROOT / "base" / "0"
    model, cp, _, cost = audit.trajectory(ctx, "base", path)
    model.load_state_dict(cp["model"])
    cfg = dict(
        cp["config"], output="last", trajectory=job.train.digest(path / "latest.pt")
    )
    row = audit.verified(path / "last", cfg, model)
    if cost["joint_pairs"] + cost["warm_pairs"] != 300016:
        raise ValueError("Wrong parent")
    x, v = audit.old.audit.scores(ctx, cv, data, path / "last", row)
    return x[None, :], v[None, :]


def comparison(cv, base, adjusted):
    rows = []
    for k in sorted(set(base) & set(adjusted) - {1}):
        values = {
            name: stats._validation(cv, group[k])[0]
            for name, group in (("fixed", base), ("sqrt", adjusted))
        }
        for m in stats.METRICS:
            losses = {a: r[m] for a, r in values.items()}
            (effect,) = stats.opt._paired(
                cv, losses, [("sqrt", "fixed")], cv.masks["all"]
            )
            rows.append(dict(k=k, metric=m, **effect))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-k", type=int, choices=(3, 9, 27), default=27)
    parser.add_argument("--fixed-only", action="store_true")
    args = parser.parse_args()
    dest = OUT
    if args.max_k < 27 or args.fixed_only:
        dest = dest / f"preview_{args.max_k}_{'fixed' if args.fixed_only else 'both'}"
    dest.mkdir(parents=True, exist_ok=True)
    ctx = job.base.prepare(0)
    cv = audit.ctrl.CalibrationCV()
    data = audit.pool.TrainingSet(job.p4.load_records("train"))
    x, v = single(ctx, cv, data)
    parent_od = job.read(audit.run.ROOT / "base/0/last/result.json")["od_slope"]
    diagnostics, validation, phases, distances = [], {}, [], []
    inputs = {"base": job.train.digest(audit.run.ROOT / "base/0/last/result.json")}
    for rule in ("fixed",) if args.fixed_only else ("fixed", "sqrt"):
        train, val = {1: x}, {1: v}
        for k in (3, 9, 27):
            if k > args.max_k:
                break
            if k == 3 and rule == "fixed":
                train[k], val[k] = audit.short_scores(ctx, cv, data, inputs)
            else:
                train[k], val[k], detail = collect(ctx, cv, data, k, rule)
                diagnostics.append(detail)
            print("Verified", rule, k, flush=True)
        validation[rule] = val
        reports = stats.analyze(cv, data, ctx[3], train, val, dest / rule)
        for row in reports["summary"].itertuples():
            changes, phase = phase_metrics(ctx, cv, row.k, rule, val[row.k], parent_od)
            distances.extend(changes)
            phases.append(dict(**phase, joint_oof=row.oof, joint_oof_mean=row.oof_mean))
        print(
            rule,
            reports["summary"][
                ["k", "train", "plan", "oof", "oof_mean", "oof_gain", "score_avg_refit"]
            ]
            .round(7)
            .to_string(index=False),
            sep="\n",
        )
        print(
            reports["contrasts"]
            .query("metric=='oof_mean'")[
                ["k", "reference", "delta", "account_lo", "account_hi", "min", "max"]
            ]
            .round(7)
            .to_string(index=False)
        )
    shifts = pd.DataFrame(distances)
    shifts.to_csv(dest / "displacements.csv", index=False)
    means = shifts.groupby(["k", "rule"])[
        ["warm_cnn_l2", "joint_cnn_l2", "joint_attention_l2", "warm_od", "joint_od"]
    ].mean()
    pd.DataFrame(phases).join(means, on=["k", "rule"]).to_csv(
        dest / "phases.csv", index=False
    )
    if not args.fixed_only:
        comparison(cv, validation["fixed"], validation["sqrt"]).to_csv(
            dest / "lr_effect.csv", index=False
        )
    if diagnostics:
        log = pd.concat(diagnostics, ignore_index=True)
        log.to_csv(dest / "trajectories.csv", index=False)
        by_stage = log.groupby(["k", "rule", "stage"]).agg(
            steps=("steps", "sum"),
            pairs=("pairs", "sum"),
            clips=("clips", "sum"),
            peak=("peak", "max"),
            grad_max=("grad_max", "max"),
            avg_member_squared_rates=("sum_squared_rates", "mean"),
            seconds=("seconds", "sum"),
        )
        by_stage["clip_fraction"] = by_stage.clips / by_stage.steps
        by_stage.to_csv(dest / "gradients.csv")
    job.train.dump(
        dest / "inputs.json",
        dict(
            results=inputs,
            script=job.train.digest(__file__),
            metrics=job.train.digest(stats.__file__),
            fold_seed=cv.fold_seed,
            draws=audit.ctrl.study.DRAWS,
        ),
    )


if __name__ == "__main__":
    main()
