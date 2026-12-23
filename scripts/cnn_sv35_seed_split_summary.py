"""Verify equal-budget H60 training and evaluate the fixed ensemble on train and val."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_split as split, cnn_sv35_seed_tail_summary as audit  # noqa: E402

job, ctrl, budget = split.job, audit.ctrl, audit.budget
OUT = job.ROOT / "split_summary"


def verify_budget(ctx):
    members = [split.plans(ctx, s) for s in split.MEMBERS]
    k = job.base.schedules()[ctx[-1]["seed"]][0][0]
    for stage, items in enumerate([ctx[3][:k], ctx[3][k:]]):
        parts = [m[stage] for m in members]
        if sum(map(len, parts)) != len(items):
            raise ValueError("Wrong number of batches")
        merged = [parts[i % 3][i // 3] for i in range(len(items))]
        if job.train.plan_digest(merged) != job.train.plan_digest(items):
            raise ValueError("Changed batch contents or stage")
    return members


def checkpoint(path, model, cfg):
    if not job.check(path, cfg):
        raise ValueError(f"Missing endpoint {path}")
    result = job.read(path / "result.json")
    for name in ("latest.pt", "final.pt"):
        cp = torch.load(path / name, map_location="cpu", weights_only=True)
        model.load_state_dict(cp["model"], strict=True)
        if (
            cp["config"] != cfg
            or job.rf.old.state_digest(model) != result["state"]
            or model.od_slope.item() != result["od_slope"]
            or model.local.conv1.weight[:, 12:].count_nonzero()
        ):
            raise ValueError(f"Invalid state {path}")
        if name == "latest.pt":
            opt = job.train.optimizer_for(model, cfg["stage"])
            groups = [g["base_lr"] for g in opt.param_groups]
            opt.load_state_dict(cp["optimizer"])
            if (
                cp["step"] != cfg["steps"]
                or {int(v["step"].item()) for v in opt.state.values()} != {cp["step"]}
                or set(opt.state) != {p for p in model.parameters() if p.requires_grad}
                or any(
                    g["base_lr"] != lr or not math.isclose(g["lr"], 0.1 * lr)
                    for g, lr in zip(opt.param_groups, groups, strict=True)
                )
            ):
                raise ValueError(f"Bad AdamW termination {path}")
    return result


def short_runs(ctx, cv, data, inputs):
    parent = ctx[-1]["seed"]
    train, val, counts = [], [], []
    for member, stages in enumerate(verify_budget(ctx)):
        model = source = None
        for stage, plan in zip(("warm", "joint"), stages, strict=True):
            path = split.ROOT / str(parent) / str(member) / stage
            model = split.stage_model(ctx, member, stage, model)
            cfg = split.config(ctx, member, stage, model, plan, source)
            row = checkpoint(path, model, cfg)
            source = job.train.digest(path / "final.pt")
            inputs[f"{member}/{stage}"] = job.train.digest(path / "result.json")
            counts.append(
                dict(
                    member=member,
                    stage=stage,
                    start=cfg["start"],
                    pairs=cfg["pairs"],
                    steps=cfg["steps"],
                    seconds=row["seconds"],
                    checkpoint=source,
                )
            )
            if stage == "warm":
                ctrl.validate_val(cv, path, row)
            else:
                x, v = audit.scores(ctx, cv, data, path, row)
                train.append(x)
                val.append(v)
    frame = pd.DataFrame(counts)
    if frame.start.nunique() != 6 or frame.checkpoint.nunique() != 6:
        raise ValueError("Shared model detected")
    return np.stack(train), np.stack(val), frame


def long_runs(ctx, cv, data, inputs):
    tr, val = {}, {}
    # The tail analysis independently checked optimizer state and the original
    # checkpoints, including both ends of the post-fork LR comparison.
    manifest = job.read(audit.OUT / "joint" / "inputs.json")
    for arm in ("archive", "reference", "lower"):
        train, validation = [], []
        for s in split.MEMBERS:
            path = (
                ctrl.folder("baseline", s)
                if arm == "archive"
                else audit.run.ROOT / "joint" / str(s) / arm
            )
            row = job.read(path / "result.json")
            cfg = row["config"]
            sha = job.train.digest(path / "result.json")
            key = f"{arm}/{s}"
            plan_hash = cfg["source" if arm == "archive" else "schedule"]
            if (
                sha != manifest[key]["result"]
                or not job.check(path, cfg)
                or cfg["seed"] != s
                or plan_hash != job.p4.manifest()["plans"][str(s)]["sha256"]
            ):
                raise ValueError(f"Wrong long run {key}")
            if arm == "archive":
                ref = job.base.OUTPUT / str(s) / "H60"
                if (
                    cfg["checkpoint"] != job.train.digest(ref / "final.pt")
                    or row["files"]["val_scores.csv"]
                    != job.train.digest(ref / "val_scores.csv")
                    or cfg["start"] != row["state"]
                ):
                    raise ValueError(f"Mismatch with original H60 {s}")
            x, v = audit.scores(ctx, cv, data, path, row)
            train.append(x)
            validation.append(v)
            inputs[key] = sha
        tr[arm], val[arm] = np.stack(train), np.stack(validation)
    return tr, val


def validation_table(cv, val, parent):
    ds = cv.val
    values = {}
    for label, preds in val.items():
        row, _ = budget.val_row(cv, preds)
        if label == "short":
            values["split"] = row["oof_mean"]
            values["refit"] = row["score_avg_refit"]
            values["short_avg"] = row["oof"]
        else:
            values[label + "_avg"] = row["oof"]
        for i in split.MEMBERS:
            values[f"{label}_{i}"] = row[f"oof_{i}"]
    refs = [f"archive_{parent}"] + [
        k for k in values if k not in {"split", f"archive_{parent}"}
    ]
    pairs = [("split", k) for k in refs] + [
        ("refit", f"{name}_{parent}") for name in ("archive", "reference", "lower")
    ]
    study = ctrl.study
    ci = study.account_intervals(ds.account, ds.weight, values, pairs, study.DRAWS)
    sens = study.leave_family(
        cv.family[ds.ia], cv.family[ds.ib], ds.weight, values, pairs
    )
    results = []
    for a, b in pairs:
        lo, hi = ci[f"{a}-{b}"]
        results.append(
            dict(
                model=a,
                reference=b,
                nll=budget.avg(values[a], ds.weight),
                control=budget.avg(values[b], ds.weight),
                delta=budget.avg(values[a] - values[b], ds.weight),
                account_lo=lo,
                account_hi=hi,
                **sens[f"{a}-{b}"],
            )
        )
    return pd.DataFrame(results)


def training_table(ctx, data, train):
    parent = ctx[-1]["seed"]
    runs = dict(split=train["short"].mean(axis=0))
    for name, scores in train.items():
        if name == "short":
            runs.update({f"short_{i}": x for i, x in enumerate(scores)})
        else:
            runs[f"{name}_{parent}"] = scores[parent]
    rows = []
    for split_name, obj in (
        ("full", data.full),
        ("plan", audit.pool.objective(ctx[3], data.chart_ids)),
    ):
        losses = {k: obj.loss_gradient(x)[0] for k, x in runs.items()}
        for k, v in losses.items():
            rows.append(
                dict(
                    objective=split_name,
                    pairs=len(obj.y),
                    model=k,
                    nll=v,
                    split_minus_model=losses["split"] - v,
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=int, choices=split.MEMBERS)
    parent = parser.parse_args().parent
    ctx = job.base.prepare(parent)
    cv = ctrl.CalibrationCV()
    data = audit.pool.TrainingSet(job.p4.load_records("train"))
    if len(cv.val.y) != 117450 or len(data.full.y) != 4920549:
        raise ValueError("Incomplete SV35 data")
    inputs = {}
    tr, val = long_runs(ctx, cv, data, inputs)
    tr["short"], val["short"], counts = short_runs(ctx, cv, data, inputs)
    dest = OUT / str(parent)
    dest.mkdir(exist_ok=True, parents=True)
    for label, table in (
        ("budget", counts),
        ("validation", validation_table(cv, val, parent)),
        ("train", training_table(ctx, data, tr)),
    ):
        table.to_csv(dest / (label + ".csv"), index=False)
        print(
            label,
            table.drop(columns=["start", "checkpoint"], errors="ignore")
            .round(7)
            .to_string(index=False),
            sep="\n",
        )
    job.train.dump(
        dest / "inputs.json",
        dict(
            results=inputs,
            parent=parent,
            summary=job.train.digest(__file__),
            plan=ctx[-1]["schedule_sha256"],
            fold_seed=cv.fold_seed,
            account_draws=ctrl.study.DRAWS,
        ),
    )


if __name__ == "__main__":
    main()
