"""Audit S24 and compare strictly on original validation with Factor50 D.bt."""

import argparse
import itertools
import os
from pathlib import Path
import sys
import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_eval as ev, cnn_sv35_s24_train as run

ROOT = run.ROOT
STAGES = ("warm", "joint", "extension")
SEEDS = (0, 1, 2)


def folder(arm, seed, stage):
    if stage == "extension":
        return (ROOT if arm == "S24" else ev.ROOT) / "D/bt" / str(seed)
    base = ROOT / "D" if arm == "S24" else ev.p4.RUN_DIR / "lambda30/L1"
    return base / "A" / str(seed) / stage


def audit(arm, seed, stage):
    root = folder(arm, seed, stage)
    info = ev.job.read(root / "result.json")
    cfg = info["config"]
    ref = ev.job.read(run.PLAN / "plans.json")["plans"][str(seed)]
    assert ev.job.check(root, cfg) and ev.job.read(root / "config.json") == cfg
    assert {"val_scores.csv", "final.pt"} <= info["files"].keys()
    assert cfg["stage"] == stage and cfg["seed"] == seed and cfg["objective"] == "bt"
    assert (
        cfg["period_rule"] == "C"
        and cfg["sampling_arm"] == "L1"
        and cfg["ln_half"]
        and cfg["sigma_ms"] == 0
    )
    control = ev.job.read(folder("base", seed, stage) / "config.json")
    for name in (
        "steps",
        "offset",
        "total_views",
        "scale",
        "train_rows",
        "sources",
        "stats",
        "events",
        "arm",
        "parameters",
        "max_frames",
        "end_lr",
        "precision",
    ):
        assert cfg[name] == control[name], name
    if stage == "warm":
        assert cfg["initial"] == control["initial"]
    else:
        prev = ev.job.read(
            folder(arm, seed, STAGES[STAGES.index(stage) - 1]) / "result.json"
        )
        assert (
            cfg["parent"] == prev["files"]["final.pt"]
            and cfg["parent_state"] == prev["state"]
        )
        assert cfg["plan"] == control["plan"] == ref[stage]
    if arm == "S24":
        assert cfg["s24_manifest"] == ev.train.digest(run.PLAN / "plans.json")
        assert cfg["s24_source"] == ev.train.digest(run.__file__)
        if stage == "warm":
            assert cfg["plan"] == ref["digest"]
        assert (
            cfg["parent_schedule" if stage == "extension" else "schedule"]
            == ref["prefix"]["digest"]
        )
    if stage == "extension":
        assert cfg["total_views"] == ref["total"] and info["link"][1] == 0
    return dict(
        files=info["files"],
        seconds=info["seconds"],
        gpu=info["runtime"]["gpu"],
        pairs=cfg["total_views"],
    )


def metrics(ds, family, mask, fields, interval):
    w = ds.weight[mask]
    selected = {k: v[mask] for k, v in fields.items()}
    out = dict(
        pairs=int(mask.sum()),
        metrics={k: float(np.average(x, weights=w)) for k, x in selected.items()},
    )
    contrasts = [
        (k, k.replace("S24.", "base."))
        for k in fields
        if k.startswith("S24.")
        and k.split(".")[1] in ("ensemble", "mean", "disagreement")
    ]
    out["delta"] = {a[4:]: out["metrics"][a] - out["metrics"][b] for a, b in contrasts}
    if interval and contrasts:
        out["account95"] = ev.length.account_intervals(
            ds.account[mask], w, selected, contrasts, 2000
        )
        out["leave_family"] = ev.length.leave_family(
            family[ds.ia[mask]], family[ds.ib[mask]], w, selected, contrasts
        )
    return out


def evaluate(stage, arms, mode, frames, *, score_folder=folder):
    ds = ev.p4.evaluation("val", dan=mode == "dan")
    family = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(ev.link.cv.make_folds(ds, family, "family"))
    fields, ranking, params = {}, {}, {}
    out = dict(calibration=params, groups={}, stability={})
    for arm in arms:
        raw = np.stack(
            [
                ev.read_scores(
                    score_folder(arm, s, stage) / "val_scores.csv", ds, frames
                )
                for s in SEEDS
            ]
        )
        d, u = raw.transpose(1, 0, 2)
        assert (stage in ("extension", "budget")) == bool(np.any(u))
        ranking[arm] = dict(enumerate(d))
        pred = np.sign(d[:, ds.ib] - d[:, ds.ia])
        fields[arm + ".disagreement"] = np.mean(
            [pred[i] != pred[j] for i, j in itertools.combinations(SEEDS, 2)], 0
        )
        stats = out["stability"][arm] = {}
        if np.any(u):
            stats["u_correlation"] = np.corrcoef(u)[np.triu_indices(3, 1)].tolist()
        avg = raw.mean(axis=0)
        scores = {str(i): x for i, x in enumerate(raw)}
        scores["ensemble"] = avg
        if stage in ("extension", "budget"):
            scores["d_only"] = (avg[0], np.zeros_like(avg[1]))
        for key, score in scores.items():
            name = arm + "." + key
            losses, fits = ev.crossfit(ds, folds, *score)
            params[name] = fits["floor"]
            fields[name + ".nll"] = losses["floor"]
            fields[name + ".acc"] = losses["acc"]
        for key in ("nll", "acc"):
            members = np.stack([fields[f"{arm}.{i}.{key}"] for i in SEEDS])
            fields[f"{arm}.mean.{key}"] = members.mean(0)
            means = np.average(members, axis=1, weights=ds.weight)
            stats[key + "_sd"] = float(means.std(ddof=1))
            stats[key + "_worst"] = float(means.max() if key == "nll" else means.min())
    masks = {"all": np.ones(len(ds.y), bool)}
    if mode == "dan":
        masks["near"] = ev.link.target.near_threshold(ds)
    else:
        out["consensus10"] = ev.consensus(ds, ranking)
        dur = ev.length.duration_masks(ds, [frames[k] for k in ds.ids])
        masks.update({k: dur[k] for k in ev.length.CELLS})
        ha, _ = ev.ha.load(ds, frames)
        gap = abs(ha["ensemble"][ds.ib] - ha["ensemble"][ds.ia])
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, np.inf)):
            masks[f"gap{lo}_{hi}"] = (gap >= lo) & (gap < hi)
    for name, mask in masks.items():
        if mask.any():
            out["groups"][name] = metrics(
                ds, family, mask, fields, name in ("all", "near")
            )
    all_metrics = out["groups"]["all"]["metrics"]
    if stage == "budget":
        ref = ev.job.read(ROOT / "validation.extension.json")[mode]["groups"]["all"][
            "metrics"
        ]
        for name, value in all_metrics.items():
            if name.startswith("base."):
                np.testing.assert_allclose(
                    value, ref[name.replace("base.", "S24.")], atol=1e-9, rtol=0
                )
    elif stage == "extension":
        ref = ev.job.read(ev.ROOT / "validation.ensemble.json")[mode]["groups"]["all"][
            "metrics"
        ]
        np.testing.assert_allclose(
            [all_metrics["base.ensemble." + k] for k in ("nll", "acc")],
            [ref["D.bt.floor"], ref["D.bt.acc"]],
            atol=1e-9,
            rtol=0,
        )
    print(
        stage,
        mode,
        {
            k: round(v, 7)
            for k, v in all_metrics.items()
            if "ensemble" in k or "disagreement" in k
        },
        flush=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--stage", choices=STAGES)
    args = parser.parse_args()
    os.umask(0o077)
    arms = ["base"] if args.baseline_only else ["base", "S24"]
    frames = ev.p4.ChartCache().frames
    ev.KINDS = ("floor",)
    for stage in [args.stage] if args.stage else STAGES:
        proof = {f"{a}.{s}": audit(a, s, stage) for a in arms for s in SEEDS}
        result = dict(
            stage=stage,
            proof=proof,
            script=ev.train.digest(__file__),
            split="val",
            seeds=SEEDS,
        )
        for mode in ("full", "dan"):
            result[mode] = evaluate(stage, arms, mode, frames)
        name = "baseline" if args.baseline_only else "validation"
        ev.train.dump(ROOT / f"{name}.{stage}.json", result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
