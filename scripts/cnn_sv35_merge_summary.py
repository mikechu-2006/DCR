"""Audit parameter merges and their paired restarts. Test beta is always frozen on val."""

import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_merge_train as merge  # noqa: E402
from scripts import cnn_sv35_merge_shared as shared  # noqa: E402
from scripts import cnn_sv35_length as study  # noqa: E402
from scripts.cnn_sv35_calibration import CalibrationCV  # noqa: E402
from scripts.cnn_sv35_seed_coverage import TrainingSet  # noqa: E402

job, base, ROOT = merge.job, merge.base, merge.ROOT
digest, read = job.train.digest, job.read
OUT = ROOT / "analysis"


def geometry(states):
    report = {}
    for prefix in ("local.", "attention."):
        mats = torch.stack(
            [
                torch.cat(
                    [
                        v.double().ravel()
                        for k, v in st.items()
                        if k.startswith(prefix) and v.ndim >= 2
                    ]
                )
                for st in states
            ]
        )
        unit = torch.nn.functional.normalize(mats)
        sims = [
            float(unit[i] @ unit[j]) for i, j in combinations(range(len(states)), 2)
        ]
        ratio = float(mats.mean(0).norm() / mats.norm(dim=1).mean())
        report[prefix.rstrip(".")] = dict(cosines=sims, retained_norm=ratio)
    return report


def check_checkpoint(folder, cfg, model):
    if not job.check(folder, cfg):
        raise ValueError(f"No verified model at {folder}")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    info = read(folder / "result.json")
    model.load_state_dict(ck["model"])
    if (
        ck["config"] != cfg
        or job.rf.old.state_digest(model) != info["state"]
        or model.local.conv1.weight[:, 12:].count_nonzero()
        or model.od_slope.item() != info["od_slope"]
    ):
        raise ValueError(f"Invalid merged endpoint at {folder}")
    return info


def validate(cv, x, ref=None):
    raw = cv.val.evaluate(dict(zip(cv.val.ids, x, strict=True)))
    if ref is not None:
        np.testing.assert_allclose(
            list(raw.values()), [ref[k] for k in raw], rtol=1e-6, atol=1e-8
        )
    raw["uncalibrated"] = float(
        np.average(cv.val.losses(x, 1.0), weights=cv.val.weight)
    )
    raw["oof"] = float(
        np.average(
            cv.crossfit(x, include_length=False)["global_loss"], weights=cv.val.weight
        )
    )
    return raw


def mimicry(ds, target, estimate):
    """Compare two functions directly without relying on the outcomes at evaluation."""
    t = target[ds.ib] - target[ds.ia]
    z = estimate[ds.ib] - estimate[ds.ia]

    def avg(v):
        return float(np.average(v, weights=ds.weight))

    return dict(
        kl=avg(np.logaddexp(0, z) - np.logaddexp(0, t) - expit(t) * (z - t)),
        probability_mae=avg(np.abs(expit(t) - expit(z))),
        direction_disagreement=avg(np.sign(t) != np.sign(z)),
    )


def zero_checks(cv, ctx):
    report = {}
    for label in ("mean", "aligned0", "aligned1"):
        if label == "mean":
            states, hashes = merge.sources(ctx)
            members = [base.OUTPUT / str(i) / "H60" for i in merge.SEEDS]
        else:
            states, hashes = merge.shared(ctx, int(label[-1]))
            members = [job.ROOT / "factors" / task for task in hashes]
        model = merge.averaged(base.NoSV("H60", 0, ctx[-2]), states)
        cfg = dict(
            arm=label.rstrip("01"),
            source=hashes,
            initial=job.rf.old.state_digest(model),
            script=digest(merge.__file__),
        )
        folder = ROOT / "zero" / label
        info = check_checkpoint(folder, cfg, model)
        if info["state"] != cfg["initial"]:
            raise ValueError("Zero step changed parameters")
        raw = cv.read_scores(folder / "val_scores.csv")
        scores = np.array([cv.read_scores(f / "val_scores.csv") for f in members])
        odds = np.array(
            [ctx[0].od[i] for i in cv.val.ids], dtype=np.float32
        ) * np.float32(info["od_slope"])
        report[label] = dict(
            geometry=geometry(states),
            parameters=validate(cv, raw, info["val"]),
            prediction=validate(cv, scores.mean(0)),
            members=[validate(cv, v) for v in scores],
            od_only=validate(cv, odds.astype(float)),
            without_od=validate(cv, raw - odds),
        )
        r = report[label]
        target = scores.mean(0) * r["prediction"]["beta"]
        r["imitation"] = mimicry(cv.val, target, raw * r["parameters"]["beta"])
        r["individual_imitation"] = [
            mimicry(cv.val, target, x * v["beta"])
            for x, v in zip(scores, r["members"], strict=True)
        ]
        print(
            label,
            "members,score mean,param mean,accuracy",
            np.mean([m["nll"] for m in r["members"]]),
            r["prediction"]["nll"],
            r["parameters"]["nll"],
            r["parameters"]["acc_record"],
            flush=True,
        )
    job.train.dump(OUT / "zero.json", report)
    return report


def read_split(folder, ds, cache, ck):
    meta = read(folder / "test_meta.json")
    path = folder / "test_scores.csv"
    if (
        meta["checkpoint_sha256"] != ck
        or meta["test_scores_sha256"] != digest(path)
        or meta["charts"] != len(ds.ids)
    ):
        raise ValueError(f"Mismatched test export {folder}")
    df = pd.read_csv(path, float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True
    )
    np.testing.assert_array_equal(
        df.loc[ds.ids, "n_frames"], [cache.frames[i] for i in ds.ids]
    )
    return ds.vector(df.score.to_dict())


def vector_train(folder, train, cache):
    df = pd.read_csv(
        folder / "train_scores.csv", float_precision="round_trip"
    ).set_index("beatmap_id", verify_integrity=True)
    np.testing.assert_array_equal(np.sort(df.index), train.all_charts)
    np.testing.assert_array_equal(df.n_frames, [cache.frames[i] for i in df.index])
    if not np.isfinite(df.score).all():
        raise ValueError(folder)
    return df.loc[train.chart_ids, "score"].to_numpy()


def paired_stats(ds, values, comparisons):
    fam = job.p4.chart_table().loc[ds.ids, "beatmapset_id"].to_numpy()
    return dict(
        means={a: float(np.average(v, weights=ds.weight)) for a, v in values.items()},
        ci=study.account_intervals(
            ds.account, ds.weight, values, comparisons, study.DRAWS
        ),
        leave=study.leave_family(
            fam[ds.ia], fam[ds.ib], ds.weight, values, comparisons
        ),
    )


def audit_shared(cv, first):
    """The common-initialization control never reads test labels or predictions."""
    train = TrainingSet(job.p4.load_records("train"))
    rows = []
    estimates = {}
    for s in range(2):
        ctx = first if s == 0 else base.prepare(s)
        basepath = job.ROOT / "factors" / merge.SHARED[s][0]
        parents = [
            cv.read_scores(job.ROOT / "factors" / key / "val_scores.csv")
            for key in merge.SHARED[s]
        ]
        points = {
            "member_start": cv.read_scores(basepath / "val_scores.csv"),
            "prediction_start": np.mean(parents, axis=0),
            "shared_start": cv.read_scores(
                ROOT / "zero" / f"aligned{s}" / "val_scores.csv"
            ),
        }
        hashes = []
        for arm in shared.ARMS:
            path = shared.ROOT / (arm + str(s))
            model, _, config = shared.prepare(ctx, arm, s)
            info = check_checkpoint(path, config, model)
            points[arm] = cv.read_scores(path / "val_scores.csv")
            validate(cv, points[arm], info["val"])
            hashes.append(config["sha"])
            for i, step in enumerate(config["intermediate"], 1):
                points[arm + f"_q{i}"] = cv.read_scores(
                    path / f"step{step}" / "val_scores.csv"
                )
        if len(set(hashes)) != 1:
            raise ValueError("Plan changed between paired models")
        for label, x in points.items():
            entry = dict(seed=s, arm=label, **validate(cv, x))
            target = points["prediction_start"]
            entry.update(
                mimicry(
                    cv.val, target * validate(cv, target)["beta"], x * entry["beta"]
                )
            )
            if label in shared.ARMS:
                full = vector_train(shared.ROOT / (label + str(s)), train, ctx[0])
                entry["train"] = train.full.loss_gradient(full)[0]
            rows.append(entry)
            if "_q" not in label:
                estimates.setdefault(label, []).append(cv.val.losses(x, entry["beta"]))
    contrasts = [
        ("shared", "member"),
        ("shared", "shared_start"),
        ("shared", "prediction_start"),
        ("member", "member_start"),
        ("shared_start", "member_start"),
    ]
    agg = {k: np.mean(v, axis=0) for k, v in estimates.items()}
    job.train.dump(OUT / "same_intervals.json", paired_stats(cv.val, agg, contrasts))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "same.csv", index=False)
    print(table.round(6).to_string(index=False))


def audit(cv, first):
    ds = job.p4.evaluation("test")
    train = TrainingSet(job.p4.load_records("train"))
    rows, trajectory, folders = [], [], {}
    by = {"val": {}, "test": {}, "oof": {}}

    def entry(name, val, training, test, ref=None):
        v = validate(cv, val, ref)
        if name in by["val"]:
            raise ValueError(name)
        by["val"][name] = cv.val.losses(val, v["beta"])
        by["oof"][name] = cv.crossfit(val, include_length=False)["global_loss"]
        t = {}
        if test is not None:
            t = ds.evaluate(dict(zip(ds.ids, test, strict=True)), beta=v["beta"])
            by["test"][name] = ds.losses(test, v["beta"])
        rows.append(
            dict(
                name=name,
                train=train.full.loss_gradient(training)[0],
                val=v["nll"],
                val_oof=v["oof"],
                val_raw=v["uncalibrated"],
                beta=v["beta"],
                val_acc=v["acc_record"],
                test=t.get("nll"),
                test_acc=t.get("acc_record"),
            )
        )

    entry(
        "zero",
        cv.read_scores(ROOT / "zero/mean/val_scores.csv"),
        vector_train(ROOT / "zero/mean", train, first[0]),
        None,
    )
    for s in merge.SEEDS:
        ctx = first if s == 0 else base.prepare(s)
        records = {}
        for arm in ("original", *merge.ARMS):
            if arm == "original":
                path = base.OUTPUT / str(s) / "H60"
                aux = job.ROOT / str(s) / "baseline"
                row = read(aux / "result.json")
                cfg = row["config"]
                _, baseline = job.rf.load_checkpoint(
                    path, base.initialize(ctx, "H60", "joint")[1]
                )
                ck = baseline["checkpoint_sha256"]
                if (
                    not job.check(aux, cfg)
                    or cfg["checkpoint"] != ck
                    or row["files"]["val_scores.csv"] != baseline["val_scores_sha256"]
                ):
                    raise ValueError("Original baseline mismatch")
            else:
                path = aux = ROOT / "continue" / (arm + str(s))
                model, _, cfg = merge.prepare(ctx, arm, s)
                row = check_checkpoint(path, cfg, model)
                ck = row["files"]["final.pt"]
                records[arm] = cfg
                meta = read(path / "test_meta.json")
                if meta["seed"] != s or meta["arm"] != arm:
                    raise ValueError("Incorrect test tags")
                for i, step in enumerate(cfg["intermediate"], 1):
                    sub = path / f"step{step}"
                    vals = validate(
                        cv,
                        cv.read_scores(sub / "val_scores.csv"),
                        read(sub / "metrics.json")["val"],
                    )
                    trajectory.append(dict(arm=arm, seed=s, quarter=i, **vals))
                trajectory.append(
                    dict(
                        arm=arm,
                        seed=s,
                        quarter=4,
                        **validate(cv, cv.read_scores(path / "val_scores.csv")),
                    )
                )
            test = read_split(path, ds, ctx[0], ck)
            records_val = cv.read_scores(path / "val_scores.csv")
            train_raw = vector_train(aux, train, ctx[0])
            folders[arm, s] = (records_val, train_raw, test)
            entry(arm + str(s), records_val, train_raw, test, row["val"])
        for key in (
            "sha",
            "steps",
            "additional",
            "recipe",
            "rates",
            "intermediate",
            "trainer",
            "script",
        ):
            if records["mean"][key] != records["solo"][key]:
                raise ValueError(f"Broken pairing {s} {key}")
        if (
            records["mean"]["initial"] != read(ROOT / "zero/mean/result.json")["state"]
            or records["solo"]["initial"]
            != read(job.ROOT / str(s) / "baseline/result.json")["state"]
        ):
            raise ValueError("Invalid restart")
    arms = ("original", *merge.ARMS)
    for arm in arms:
        entry(
            arm + "_avg",
            *[
                np.mean([folders[arm, s][i] for s in merge.SEEDS], axis=0)
                for i in range(3)
            ],
        )
    contrasts = [
        ("mean", "solo"),
        ("mean", "original"),
        ("solo", "original"),
        ("mean", "original_avg"),
        ("solo", "original_avg"),
        ("mean_avg", "solo_avg"),
        ("mean_avg", "original_avg"),
        ("solo_avg", "original_avg"),
    ]
    results = {}
    for part, preds in by.items():
        aggregate = {k: v for k, v in preds.items() if k.endswith("_avg")}
        for a in arms:
            aggregate[a] = np.mean([preds[a + str(s)] for s in merge.SEEDS], axis=0)
        results[part] = paired_stats(
            ds if part == "test" else cv.val, aggregate, contrasts
        )
    job.train.dump(OUT / "intervals.json", results)
    table = pd.DataFrame(rows)
    raw_target = np.mean([folders["original", s][0] for s in merge.SEEDS], axis=0)
    target = raw_target * validate(cv, raw_target)["beta"]
    imitation = {}
    for (arm, s), (x, _, _) in folders.items():
        imitation[arm + str(s)] = mimicry(cv.val, target, x * validate(cv, x)["beta"])
    job.train.dump(OUT / "imitation.json", imitation)
    table.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(trajectory).to_csv(OUT / "trace.csv", index=False)
    print(table.round(6).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--zero-only", action="store_true")
    flags.add_argument("--shared-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    cv, ctx = CalibrationCV(), base.prepare(0)
    zero_checks(cv, ctx)
    if args.shared_only:
        audit_shared(cv, ctx)
    elif not args.zero_only:
        audit(cv, ctx)


if __name__ == "__main__":
    main()
