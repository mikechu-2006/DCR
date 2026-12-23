"""Paired sampling study with a locked validation fit and unchanged A995 evaluation."""

import argparse
from itertools import combinations
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_lambda_plan as plan,
    cnn_sv35_lambda_train as run,
    cnn_sv35_period_eval as old,
    cnn_sv35_period_noise_audit as audit,
    cnn_sv35_length as length,
)
from dcr import cnn_p4_period_c as clean

ROOT = run.ROOT
VAL = ROOT / "validation.json"
read, digest = run.job.read, run.train.digest


def verify(arm, seed):
    if arm == "Base":
        return old.verify("C", seed)
    ref, draws = run.checked_plan(arm, seed)
    manifest = ROOT / "plans" / arm / "plans.json"
    meta = read(manifest)
    assert meta["train"] == clean.manifest()["train"]
    assert meta["oracle"] == digest(plan.POLICY.with_name("a995_c.npz"))
    assert meta["bins"] == digest(plan.POLICY) and meta["gentle"] == digest(
        plan.sam.gap.__file__
    )
    base = old.export.folder("C", seed).parent
    folder = ROOT / arm / "A" / str(seed)
    seconds, lo = 0, 0
    result = None
    for stage, hi in zip(("warm", "joint"), ref["steps"], strict=True):
        loc = folder / stage
        cfg = read(base / stage / "result.json")["config"].copy()
        cfg.update(
            schedule=ref["digest"],
            sampling_arm=arm,
            sampling_source=digest(run.__file__),
            sampling_manifest=digest(manifest),
            plan=run.train.plan_digest(draws[lo:hi]),
        )
        if stage == "joint":
            assert result is not None
            cfg.update(parent=result["files"]["final.pt"], parent_state=result["state"])
            ck = run.torch.load(
                folder / "warm/final.pt", map_location="cpu", weights_only=True
            )
            stats = read(run.exp.base.moments.STATS)
            net = run.exp.base.NoSV("H60", seed, stats)
            missing, extra = net.load_state_dict(ck["model"], strict=False)
            assert (
                set(missing) == {"attention." + k for k in net.attention.state_dict()}
                and not extra
            )
            cfg["initial"] = run.job.rf.old.state_digest(net)
        result = read(loc / "result.json")
        assert cfg == result["config"] == read(loc / "config.json") and run.job.check(
            loc, cfg
        )
        assert cfg["total_views"] == sum(len(x[3]) for x in draws[:hi])
        seconds += result["seconds"]
        lo = hi
    return dict(
        checkpoint=result["files"]["final.pt"],
        val=result["files"]["val_scores.csv"],
        schedule=ref["digest"],
        seconds=seconds,
        views=ref["views"][-1],
        forwards=sum(len(row[0]) for row in draws),
    )


def predictions(arms, locked):
    proof, scores = {}, {}
    for arm in arms:
        name, root = ("C", old.ROOT) if arm == "Base" else (arm, ROOT)
        for seed in range(3):
            key = f"{arm}.{seed}"
            row = proof[key] = verify(arm, seed)
            if locked is None:
                path = root / name / "A" / str(seed) / "joint/val_scores.csv"
                assert digest(path) == row["val"]
                scores[key] = old.read_score(path, "val")
            else:
                assert row == locked["proof"][key]
                path = root / "predictions" / name / str(seed) / "test_scores.csv"
                meta = read(path.with_name("meta.json"))
                expected = dict(
                    arm=name,
                    seed=seed,
                    source=digest(old.export.__file__),
                    test=digest(path),
                    mass=old.export.MASS_SHA,
                    checkpoint=row["checkpoint"],
                    val=row["val"],
                )
                assert expected.items() <= meta.items()
                row["test"] = meta["test"]
                scores[key] = old.read_score(path, "test")
        scores[arm + ".ens"] = pd.concat(
            [scores[f"{arm}.{s}"] for s in range(3)], axis=1
        ).mean(axis=1)
    return scores, proof


def evaluate(arms, scores, mode, locked):
    part = "val" if locked is None else "test"
    ds = old.p4.evaluation(part, dan=mode == "dan")
    family = old.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    folds = None
    if locked is None:
        folds = list(old.cv.make_folds(ds, family, "family"))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([h for _, _, h in folds])), np.arange(len(ds.y))
        )
    out = dict(beta={})
    values = {}
    for key, series in scores.items():
        d = series.loc[ds.ids].to_numpy()
        x = d[ds.ib] - d[ds.ia]
        z, beta = old.logits(
            ds, x, folds, None if locked is None else locked[mode]["beta"][key]
        )
        out["beta"][key] = beta
        values[key] = np.logaddexp(0, z) - ds.y * z
        values[key + "_acc"] = ((np.sign(x) + 1) * 0.5 == ds.y).astype(float)
        if locked is not None:
            np.testing.assert_allclose(
                ds.evaluate(series.to_dict(), beta=beta)["nll"],
                np.average(values[key], weights=ds.weight),
                atol=1e-12,
                rtol=0,
            )
    if mode == "dan":
        masks = dict(all=np.ones(len(ds.y), bool), near=old.target.near_threshold(ds))
    else:
        frames = old.p4.ChartCache().frames
        durations = length.duration_masks(ds, np.array([frames[i] for i in ds.ids]))
        masks = {k: durations[k] for k in ("all", *length.CELLS)}
        means = pd.DataFrame(
            {"A" if a == "Base" else a: scores[a + ".ens"] for a in arms}
        )
        with patch.object(audit, "arms", list(means)):
            out["majority"] = audit.majority(ds, means)
        for counts in out["majority"].values():
            counts["Base"] = counts.pop("A")
    prior = read(
        old.ROOT / ("validation.json" if locked is None else "evaluation.json")
    )[mode]
    pairs = [(a + t, b + t) for b, a in combinations(arms, 2) for t in ("", "_acc")]
    single = {
        a + t: np.mean([values[f"{a}.{s}{t}"] for s in range(3)], axis=0)
        for a in arms
        for t in ("", "_acc")
    }
    ensemble = {a + t: values[a + ".ens" + t] for a in arms for t in ("", "_acc")}
    for name, mask in masks.items():
        main = name in ("all", "near")
        draws = 2000 if pairs and main else 0
        cell = out[name] = old.ev.paired(ds, family, mask, single, pairs, draws)
        if not main:
            continue
        cell["ensemble"] = old.ev.paired(ds, family, mask, ensemble, pairs, draws)
        archive = read(old.ROOT / "ensemble" / f"{part}.json")[mode][name]["metrics"]
        for suffix in ("", "_acc"):
            np.testing.assert_allclose(
                cell["ensemble"]["metrics"]["Base" + suffix],
                archive["C" + suffix],
                atol=1e-11,
                rtol=0,
            )
        cell["by_seed"] = by_seed = {
            k: float(np.average(v[mask], weights=ds.weight[mask]))
            for k, v in values.items()
            if ".ens" not in k
        }
        for s in range(3):
            for t in ("", "_acc"):
                np.testing.assert_allclose(
                    by_seed[f"Base.{s}{t}"],
                    prior[name]["by_seed"][f"C{s}{t}"],
                    atol=1e-11,
                    rtol=0,
                )
        for a, b in combinations(arms, 2):
            for t in ("", "_acc"):
                rec = cell["contrasts"][b + t + "-" + a + t]
                rec["deltas"] = [
                    by_seed[f"{b}.{s}{t}"] - by_seed[f"{a}.{s}{t}"] for s in range(3)
                ]
                np.testing.assert_allclose(
                    np.mean(rec["deltas"]), rec["delta"], atol=1e-12, rtol=0
                )
        print(part, mode, name, cell["metrics"], flush=True)
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    opts = cli.add_mutually_exclusive_group()
    opts.add_argument("--baseline-only", action="store_true")
    opts.add_argument("--test", metavar="VALIDATION_SHA256")
    args = cli.parse_args()
    locked = None
    sources = {
        Path(p).name: digest(p)
        for p in [
            __file__,
            old.__file__,
            old.cv.__file__,
            length.__file__,
            old.ev.__file__,
            audit.__file__,
            old.target.__file__,
            old.p4.__file__,
            clean.INFO,
        ]
    }
    if not __debug__:
        raise RuntimeError("Evaluation requires enabled verification checks")
    if args.test:
        if digest(VAL) != args.test:
            raise ValueError("Expected the locked validation file")
        locked = read(VAL)
        assert locked["sources"] == sources
    arms = ("Base",) if args.baseline_only else ("Base", *run.ARMS)
    scores, proof = predictions(arms, locked)
    out = dict(sources=sources, proof=proof, validation=args.test)
    for mode in ("full", "dan"):
        out[mode] = evaluate(arms, scores, mode, locked)
    if not args.baseline_only:
        path = VAL if locked is None else ROOT / "evaluation.json"
        run.train.dump(path, out)
        print(path, digest(path))


if __name__ == "__main__":
    main()
