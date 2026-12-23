"""Verify matched M training provenance. Measure validation paths and chart exposure."""

from pathlib import Path
import argparse
import math
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_train as run, cnn_sv35_oracle_compare as compare  # noqa: E402
from scripts import cnn_sv35_oracle_continue as extra  # noqa: E402
from scripts.cnn_sv35_seed_pool_train import TrainingSet, objective  # noqa: E402

job, ctrl, ROOT = run.job, compare.ctrl, run.ROOT


def validate_state(model, path, cfg, report):
    digest = job.rf.old.state_digest
    final = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
    if final["config"] != cfg:
        raise ValueError("Wrong endpoint config")
    model.load_state_dict(final["model"], strict=True)
    if (
        model.arm != "M"
        or model.field != 1601
        or model.attention is not None
        or digest(model) != report["state"]
        or model.od_slope.item() != report["od_slope"]
        or model.local.conv1.weight[:, 12:].count_nonzero()
        or cfg["parameters"] != 503490
    ):
        raise ValueError(f"Wrong M model {path}")
    if "archive" in cfg:
        return
    last = torch.load(path / "latest.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(last["model"], strict=True)
    opt = job.train.optimizer_for(
        model, "joint" if cfg["stage"] == "continue" else cfg["stage"]
    )
    expected = [(g["base_lr"], g["weight_decay"]) for g in opt.param_groups]
    opt.load_state_dict(last["optimizer"])
    if (
        last["config"] != cfg
        or last["step"] != cfg["steps"]
        or digest(model) != report["state"]
        or set(opt.state) != set(p for p in model.parameters() if p.requires_grad)
        or {int(v["step"].item()) for v in opt.state.values()} != {cfg["steps"]}
        or any(
            (g["base_lr"], g["weight_decay"]) != e
            or not math.isclose(g["lr"], 0.1 * e[0])
            for g, e in zip(opt.param_groups, expected, strict=True)
        )
    ):
        raise ValueError(f"Bad last optimizer {path}")


def heldout(cv, path, row):
    pred = ctrl.validate_val(cv, path, row)
    m = cv.crossfit(pred, include_length=False)
    order = np.sign(pred[cv.val.ib] - pred[cv.val.ia])
    acc = ctrl.budget.avg((order + 1) * 0.5 == cv.val.y, cv.val.weight)
    np.testing.assert_allclose(acc, row["unscaled"]["acc_record"], rtol=0, atol=1e-12)
    return dict(
        oof=ctrl.budget.avg(m["global_loss"], cv.val.weight),
        raw=row["unscaled"]["nll"],
        beta_val=row["val"]["beta"],
        accuracy=acc,
    )


def student_exposure(data, raw, plan):
    chart_ids = data.chart_ids
    seen = np.isin(chart_ids, np.unique(np.concatenate([i[0] for i in plan])))
    full = data.full
    mask = seen[full.a].astype(int) + seen[full.b].astype(int)
    z = raw[full.b] - raw[full.a]
    loss = np.logaddexp(0.0, z) - full.y * z
    w = np.bincount(mask, weights=full.weight, minlength=3)
    values = np.bincount(mask, weights=loss * full.weight, minlength=3)
    score = objective(plan, chart_ids).loss_gradient(raw)[0]
    return dict(
        seen=int(seen.sum()),
        charts=len(seen),
        sampled=score,
        all_train=values.sum() / w.sum(),
        **{f"train_seen_{i}": values[i] / w[i] for i in range(3)},
        **{f"mass_seen_{i}": w[i] / w.sum() for i in range(3)},
    )


def audit(stages, cv, data):
    key = run.targets()[2]
    logs, exposure, path_scores = [], [], []
    for seed in range(3):
        ctx = job.base.prepare(seed)
        warm, tail = run.plans(ctx)
        for arm in run.ARMS:
            model, old = job.base.initialize(ctx, "M", "warm")
            parent = None
            folder = ROOT / str(seed) / arm
            for stage in stages:
                if arm not in compare.arms_at(stage):
                    continue
                plan = warm if stage == "warm" else tail
                full = warm if stage == "warm" else warm + tail
                path = folder / stage
                if stage == "continue":
                    model, _ = job.base.initialize(ctx, "M", "warm")
                    cfg, plan = extra.params(ctx, model, arm, folder, key)
                else:
                    cfg = run.cfg_for(ctx, arm, stage, plan, model, key, parent)
                middle = len(plan) // 2
                labels = dict(arm=arm, seed=seed, stage=stage)
                required = {"train_scores.csv", "val_scores.csv", "final.pt"}
                original = stage == "warm" and arm == "bt"
                if original:
                    archive = job.base.OUTPUT / str(seed) / "M" / "warm"
                    state, ref = job.rf.load_checkpoint(archive, old)
                    cfg["archive"] = ref["checkpoint_sha256"]
                else:
                    required.update(
                        {f"step{middle}/metrics.json", f"step{middle}/val_scores.csv"}
                    )
                if not job.check(path, cfg):
                    raise ValueError(f"Incomplete endpoint {path}")
                report = job.read(path / "result.json")
                if set(report["files"]) != required:
                    raise ValueError("File manifest mismatch")
                validate_state(model, path, cfg, report)
                if original:
                    if ref["val_scores_sha256"] != report["files"][
                        "val_scores.csv"
                    ] or not all(
                        torch.equal(model.state_dict()[k], v) for k, v in state.items()
                    ):
                        raise ValueError("Baseline not from archived M")
                else:
                    sub = path / f"step{middle}"
                    met = job.read(sub / "metrics.json")
                    prefix = [] if stage == "warm" else warm
                    path_scores.append(
                        dict(
                            **labels,
                            point="middle",
                            pairs=sum(len(i[1]) for i in prefix + plan[:middle]),
                            **heldout(cv, sub, met),
                        )
                    )
                path_scores.append(
                    dict(
                        **labels,
                        point="end",
                        pairs=sum(len(i[1]) for i in full),
                        **heldout(cv, path, report),
                    )
                )
                x, _, _ = compare.read_endpoint(ctx[0], cv, data, path)
                exposure.append(dict(**labels, **student_exposure(data, x, full)))
                parent = report["files"]["final.pt"]
                logs.append(
                    dict(
                        **labels,
                        sha=job.train.digest(path / "result.json"),
                        checkpoint=parent,
                        start=cfg["start"],
                        parent=cfg["warm_sha256"],
                        plan=cfg["plan"],
                        steps=cfg["steps"],
                        pairs=cfg["pairs"],
                        seconds=report["seconds"],
                    )
                )
    results = pd.DataFrame(logs)
    if "continue" in stages:
        tails = results.query("stage != 'warm' and arm != 'bt'").groupby(
            ["seed", "arm"]
        )
        if (
            not (tails.size() == 2).all()
            or not (tails[["plan", "parent", "start", "steps", "pairs"]].nunique() == 1)
            .all()
            .all()
        ):
            raise ValueError("Mismatched switch controls")
    if (
        results.groupby(["seed", "stage"]).plan.nunique().max() != 1
        or results.query("stage=='warm'").groupby("seed").start.nunique().max() != 1
        or results.checkpoint.nunique() != len(results)
    ):
        raise ValueError("Pairing failure")
    return dict(
        provenance=results,
        trajectory=pd.DataFrame(path_scores),
        seen=pd.DataFrame(exposure),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=compare.PHASES, default="all")
    args = parser.parse_args()
    stages = compare.PHASES[args.stage]
    tables = audit(
        stages, ctrl.CalibrationCV(), TrainingSet(job.p4.load_records("train"))
    )
    out = compare.output_path(args.stage)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "details.csv").exists():
        details = pd.read_csv(out / "details.csv").set_index(["arm", "seed", "stage"])
        for var, series in (
            ("train", tables["seen"].set_index(["arm", "seed", "stage"]).all_train),
            (
                "oof",
                tables["trajectory"]
                .query("point=='end'")
                .set_index(["arm", "seed", "stage"])
                .oof,
            ),
        ):
            np.testing.assert_allclose(
                series, details.loc[series.index, var], atol=1.0e-11, rtol=0
            )
    for name, df in tables.items():
        df.to_csv(out / (name + ".csv"), index=False)
    print("Verified M", len(tables["provenance"]))
    print(
        tables["trajectory"]
        .groupby(["stage", "point", "arm"], sort=False)
        .mean()
        .round(6)
    )
    print(tables["seen"].groupby(["stage", "arm"]).mean().round(6).to_string())


if __name__ == "__main__":
    main()
