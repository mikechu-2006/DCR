"""Validate warmup interventions using only the original validation records."""

import argparse
import itertools
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_residual90_train as t,
    cnn_sv35_residual90_plan as plan,
    cnn_sv35_factor_eval as ev,
)

ROOT = t.ROOT
STAGES = ("warm", "joint", "extension", "budget")
SEEDS = (0, 1, 2)
ARMS = ("Base", "Residual", "Confidence", "S24")
COMPARE = [
    ("Residual", "Confidence"),
    ("Residual", "Base"),
    ("Residual", "S24"),
    ("Confidence", "Base"),
    ("S24", "Base"),
]
read, sha = t.job.read, t.train.digest


def path(arm, seed, stage):
    if arm != "S24":
        return t.folder(arm, seed, stage, local=True)
    src = ROOT.parent / "S24"
    return (
        src / "to90" / str(seed)
        if stage == "budget"
        else (
            src / "D/bt" / str(seed)
            if stage == "extension"
            else src / "D/A" / str(seed) / stage
        )
    )


def audit(arm, seed, stage):
    folder = path(arm, seed, stage)
    result = read(folder / "result.json")
    cfg = result["config"]
    assert cfg == read(folder / "config.json") and t.job.check(folder, cfg)
    assert {"val_scores.csv", "final.pt"} <= result["files"].keys()
    assert (
        cfg["stage"] == stage
        and cfg["seed"] == seed
        and cfg["period_rule"] == "C"
        and cfg["sampling_arm"] == "L1"
    )
    assert (
        cfg["ln_half"]
        and cfg["sigma_ms"] == 0
        and cfg["objective"] == "bt"
        and cfg["scale"] == 0.4
    )
    ref = read(path("S24", seed, stage) / "config.json")
    for k in (
        "sources",
        "events",
        "protocol",
        "parameters",
        "steps",
        "offset",
        "total_views",
        "scale",
        "stats",
        "train_rows",
        "precision",
        "max_frames",
        "end_lr",
        "power",
        "od_input",
        "jitter",
        "random_mirror",
        "phase_ms",
        "mirror_prob",
        "sv",
        "target",
        "variant",
        "arm",
    ):
        assert cfg[k] == ref[k], (arm, stage, k)
    if arm in plan.ARMS:
        assert cfg["residual_manifest"] == sha(t.PLAN / "manifest.json")
        assert cfg["residual_source"] == sha(t.__file__) and cfg["warmup"] == arm
    if stage == "warm":
        assert cfg["initial"] == ref["initial"] == t.f.pool.INITIAL[seed]
        if arm != "S24":
            assert (
                cfg["plan"] == read(t.PLAN / "manifest.json")["plans"][str(seed)][arm]
            )
    else:
        parent = read(path(arm, seed, STAGES[STAGES.index(stage) - 1]) / "result.json")
        assert (
            cfg["parent"] == parent["files"]["final.pt"]
            and cfg["parent_state"] == parent["state"]
        )
        assert cfg["plan"] == ref["plan"]
        if stage == "budget":
            assert (
                cfg["initial"] == parent["state"] and cfg["link_init"] == parent["link"]
            )
            if arm != "S24":
                assert cfg["study_arm"] == arm and cfg["to90_source"] == sha(t.__file__)
    ck = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    assert ck["config"] == cfg and all(
        torch.isfinite(v).all() for v in ck["model"].values()
    )
    assert (
        t.job.rf.old.state_digest(SimpleNamespace(state_dict=lambda: ck["model"]))
        == result["state"]
    )
    if stage in ("extension", "budget"):
        assert ck["model"]["link"].tolist() == result["link"] and result["link"][1] == 0
    return dict(
        files=result["files"],
        state=result["state"],
        seconds=result["seconds"],
        gpu=result["runtime"]["gpu"],
        pairs=cfg["total_views"],
    )


def summarize(ds, fam, fields, mask, arms, intervals):
    w = ds.weight[mask]
    values = {k: v[mask] for k, v in fields.items()}
    metrics = {k: float(np.average(v, weights=w)) for k, v in values.items()}
    pairs = [
        (a + "." + k, b + "." + k)
        for a, b in COMPARE
        if a in arms and b in arms
        for k in ("ensemble.nll", "ensemble.acc", "mean.nll", "mean.acc", "disagree")
    ]
    out = dict(
        pairs=int(mask.sum()),
        mass=float(w.sum() / ds.weight.sum()),
        metrics=metrics,
        delta={a + "-" + b: metrics[a] - metrics[b] for a, b in pairs},
    )
    if intervals and pairs:
        keep = {
            k: values[k] for k in dict.fromkeys(itertools.chain.from_iterable(pairs))
        }
        out["account95"] = ev.length.account_intervals(
            ds.account[mask], w, keep, pairs, 2000
        )
        out["leave_family"] = ev.length.leave_family(
            fam[ds.ia[mask]], fam[ds.ib[mask]], w, keep, pairs
        )
    return out


def evaluate(stage, arms, mode, frames):
    ds = ev.p4.evaluation("val", dan=mode == "dan")
    fam = ev.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = list(ev.link.cv.make_folds(ds, fam, "family"))
    fields = {}
    rank = {}
    stability = {}
    params = {}
    for arm in arms:
        raw = np.stack(
            [
                ev.read_scores(path(arm, s, stage) / "val_scores.csv", ds, frames)
                for s in SEEDS
            ]
        )
        assert np.isfinite(raw).all()
        d, u = raw.transpose(1, 0, 2)
        assert (stage in ("extension", "budget")) == bool(np.any(u))
        rank[arm] = dict(enumerate(d))
        pred = np.sign(d[:, ds.ib] - d[:, ds.ia])
        fields[arm + ".disagree"] = np.mean(
            [pred[i] != pred[j] for i, j in itertools.combinations(SEEDS, 2)], axis=0
        )
        avg = raw.mean(0)
        scores = {str(s): raw[s] for s in SEEDS}
        scores["ensemble"] = avg
        stat = stability[arm] = {}
        if np.any(u):
            scores["d_only"] = (avg[0], np.zeros_like(avg[1]))
            stat["u_corr"] = np.corrcoef(u)[np.triu_indices(3, 1)].tolist()
        for label, score in scores.items():
            key = arm + "." + label
            losses, fits = ev.crossfit(ds, folds, *score)
            params[key] = fits["floor"]
            fields[key + ".nll"] = losses["floor"]
            fields[key + ".acc"] = losses["acc"]
        for k in ("nll", "acc"):
            stack = np.stack([fields[f"{arm}.{i}.{k}"] for i in SEEDS])
            fields[f"{arm}.mean.{k}"] = stack.mean(0)
            means = np.average(stack, axis=1, weights=ds.weight)
            stat[k + "_sd"] = float(means.std(ddof=1))
            stat[k + "_worst"] = float(means.max() if k == "nll" else means.min())
    # Mask is independent of the validation outcomes and shared by all systems.
    simple = read(ROOT / "simple.json")
    pred = ((plan.features(ds.ids) - simple["mu"]) / simple["sd"]) @ np.array(
        simple["theta"][-1]
    )
    masks = {
        "all": np.ones(len(ds.y), bool),
        "uncertain": (abs(pred[ds.ib] - pred[ds.ia]) <= np.log(1.5))
        & (fam[ds.ia] != fam[ds.ib]),
    }
    out = dict(stability=stability, params=params)
    if mode == "full":
        out["consensus10"] = ev.consensus(ds, rank)
        masks.update(
            {
                k: v
                for k, v in ev.length.duration_masks(
                    ds, [frames[i] for i in ds.ids]
                ).items()
                if k in ev.length.CELLS
            }
        )
    else:
        masks["near"] = ev.link.target.near_threshold(ds)
    groups = out["groups"] = {
        k: summarize(ds, fam, fields, m, arms, k in ("all", "uncertain", "near"))
        for k, m in masks.items()
    }
    metrics = groups["all"]["metrics"]
    if "S24" in arms:
        src = ROOT.parent / "S24"
        hist = read(
            src / "to90/validation.json"
            if stage == "budget"
            else src / f"validation.{stage}.json"
        )
        for k, v in hist[mode]["groups"]["all"]["metrics"].items():
            if k.startswith("S24."):
                np.testing.assert_allclose(
                    metrics[k.replace("disagreement", "disagree")], v, atol=1e-9, rtol=0
                )
    if "Base" in arms and stage == "extension":
        hist = read(t.f.ROOT / "replica84/validation.ensemble.json")[mode]["groups"][
            "all"
        ]["metrics"]
        np.testing.assert_allclose(
            [metrics["Base.ensemble.nll"], metrics["Base.ensemble.acc"]],
            [hist["D.bt.floor"], hist["D.bt.acc"]],
            atol=1e-9,
            rtol=0,
        )
    print(
        stage,
        mode,
        {
            arm: [
                round(metrics[arm + "." + k], 7)
                for k in ("ensemble.nll", "ensemble.acc", "disagree")
            ]
            for arm in arms
        },
        flush=True,
    )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = p.parse_args()
    os.umask(0o077)
    ev.KINDS = ("floor",)
    frames = ev.p4.ChartCache().frames
    meta = read(t.PLAN / "manifest.json")
    assert meta["simple"] == sha(ROOT / "simple.json") and meta["planner"] == sha(
        plan.__file__
    )
    for stage in [args.stage] if args.stage else STAGES:
        proof = {f"{a}.{i}": audit(a, i, stage) for a in args.arms for i in SEEDS}
        r = dict(
            split="val",
            stage=stage,
            arms=args.arms,
            seeds=SEEDS,
            script=sha(__file__),
            proof=proof,
        )
        for mode in ("full", "dan"):
            r[mode] = evaluate(stage, args.arms, mode, frames)
        prefix = "validation" if tuple(args.arms) == ARMS else "partial"
        t.train.dump(ROOT / f"{prefix}.{stage}.json", r)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
