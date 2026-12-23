"""Recheck archived H60, frozen validation masks and paired end-of-schedule models."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import cnn_sv35_window as w, cnn_sv35_length as study  # noqa: E402
from scripts import cnn_sv35_window_swap as swap  # noqa: E402
from scripts.cnn_sv35_calibration import CalibrationCV  # noqa: E402

p4, digest = w.base.p4, w.train.digest
OUT = w.OUTPUT / "summary"
SEEDS = study.SEEDS
ARMS = ("H16", "H60", "H120")


def read(path):
    return json.loads(path.read_text())


def groups(ds, frames):
    meta = p4.chart_table().loc[ds.ids]
    zero = meta.exposed.to_numpy() == 0
    quiet = zero[ds.ia] & zero[ds.ib]
    masks = study.duration_masks(ds, frames)
    masks.update(zero=quiet, exposed=~quiet, both_long_zero=quiet & masks["both_long"])
    return masks, meta.beatmapset_id.to_numpy()


def metrics(ds, frames, arms, predictions, *, intervals=True, reference="H60"):
    """predictions[(arm, seed)] holds pair loss and direction accuracy vectors."""
    masks, family = groups(ds, frames)
    pairs = [(arm, reference) for arm in arms if arm != reference]
    seeds = sorted({s for a, s in predictions})
    avg = {
        arm: [np.mean([predictions[arm, s][i] for s in seeds], axis=0) for i in (0, 1)]
        for arm in arms
    }
    out = {}
    for group, m in masks.items():
        weight = ds.weight[m]
        if not len(weight):
            continue

        def mean(x):
            return float(np.average(x[m], weights=weight))

        point = {
            arm: dict(
                nll=mean(avg[arm][0]),
                acc=mean(avg[arm][1]),
                seed_nll=[mean(predictions[arm, s][0]) for s in seeds],
            )
            for arm in arms
        }
        values = {arm: avg[arm][0][m] for arm in arms}
        values.update({"acc_" + arm: avg[arm][1][m] for arm in arms})
        comparisons = pairs + [("acc_" + a, "acc_" + b) for a, b in pairs]
        leave = study.leave_family(
            family[ds.ia[m]], family[ds.ib[m]], weight, values, comparisons
        )
        ci = (
            study.account_intervals(
                ds.account[m], weight, values, comparisons, study.DRAWS
            )
            if intervals
            else {}
        )
        out[group] = dict(
            pairs=int(m.sum()),
            mass=float(weight.sum() / ds.weight.sum()),
            points=point,
            account=ci,
            leave=leave,
            seed_acc_delta={
                a + "-" + b: [
                    mean(predictions[a, s][1].astype(float) - predictions[b, s][1])
                    for s in seeds
                ]
                for a, b in pairs
            },
            delta={a + "-" + b: mean(avg[a][0] - avg[b][0]) for a, b in pairs},
            seed_delta={
                a + "-" + b: [
                    mean(predictions[a, s][0] - predictions[b, s][0]) for s in seeds
                ]
                for a, b in pairs
            },
        )
    return out


def replay(cv, native="H60"):
    ds = cv.val
    archived = native == "H60"
    masks = tuple(w.RADII) if archived else ARMS
    preds = {k: {} for k in ("frozen", "adjusted", "oof_frozen", "oof_adjusted")}
    sources = {}
    for s in SEEDS:
        ref = (w.base.OUTPUT if archived else w.OUTPUT) / str(s) / native
        folder = w.OUTPUT / str(s) / "replay" if archived else swap.folder(s, native)
        manifest = folder / ("replay.json" if archived else "swap.json")
        base = read(ref / "result.json")
        info = read(manifest)
        if (
            info["seed"] != s
            or info["split"] != "val"
            or info.get("train", "H60") != native
            or info["script"] != digest(w.__file__ if archived else swap.__file__)
            or info["h60_sha256" if archived else "checkpoint"]
            != base["checkpoint_sha256"]
            or base["checkpoint_sha256"] != digest(ref / "final.pt")
            or base["val_scores_sha256"] != digest(ref / "val_scores.csv")
        ):
            raise ValueError(f"Invalid replay source {s}")
        sources[s] = digest(manifest)
        ref_raw = cv.read_scores(ref / "val_scores.csv")
        slope = base["validation"]["beta"]
        original = cv.crossfit(ref_raw, include_length=False)
        for arm in masks:
            radius = w.RADII[arm]
            path = folder / (arm + ".csv")
            row = info["results" if archived else "masks"][arm]
            if (
                digest(path) != row["sha256"]
                or row["radius"] != radius
                or row["field"] != 517 + 4 * radius
            ):
                raise ValueError(f"Invalid replay mask {path}")
            raw = cv.read_scores(path)
            if arm == native:
                np.testing.assert_array_equal(raw, ref_raw)
            scores = dict(zip(ds.ids, raw, strict=True))
            fit = cv.crossfit(raw, include_length=False) if arm != native else original
            acc = fit["correct"]
            for name, beta in (("frozen", slope), ("adjusted", None)):
                result = ds.evaluate(scores, beta=beta)
                if archived or name == "frozen":
                    for k, v in result.items():
                        np.testing.assert_allclose(v, row[name][k], rtol=0, atol=1e-9)
                preds[name][arm, s] = cv.losses(raw, result["beta"]), acc
            preds["oof_frozen"][arm, s] = cv.losses(raw, original["global_beta"]), acc
            preds["oof_adjusted"][arm, s] = fit["global_loss"], acc
    report = {
        name: metrics(
            ds,
            cv.frames,
            masks,
            values,
            intervals=name in ("frozen", "oof_adjusted"),
            reference=native,
        )
        for name, values in preds.items()
    }
    report["inputs"] = sources
    return report


def event_stats(folder, row):
    events = [
        json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()
    ]
    prev = row["probes"][0]["step"]
    blocks = []
    total = 0.0
    for e in events:
        n = e["step"] - prev
        if n <= 0 or e["seconds_per_step"] <= 0:
            raise ValueError(f"Non-monotonic events in {folder}")
        if n == 100 and e["probe"]["step"] < e["step"]:
            blocks.append(e["seconds_per_step"])
        total += n * e["seconds_per_step"]
        prev = e["step"]
    if prev != row["steps"] or events[-1]["views"] != row["views"] or not blocks:
        raise ValueError(f"Incomplete events in {folder}")
    return dict(
        median_s=float(np.median(blocks)),
        blocks=len(blocks),
        loop_s=total,
        peak_gib=max(e["peak_gib"] for e in events),
    )


def common_window(cv):
    """Compare training windows at fixed H60 inference or their native radius."""
    report = {}
    for inference in ("H60", "native"):
        pred = {"global": {}, "length": {}}
        for s in SEEDS:
            for a in ARMS:
                folder = (
                    w.OUTPUT / str(s) / "replay" if a == "H60" else swap.folder(s, a)
                )
                target = a if inference == "native" else inference
                fit = cv.crossfit(cv.read_scores(folder / (target + ".csv")))
                for k in pred:
                    pred[k][a, s] = fit[k + "_loss"], fit["correct"]
        report[inference] = {
            k: metrics(cv.val, cv.frames, ARMS, p) for k, p in pred.items()
        }
    return report


def endpoint(ctx, arm, cv):
    model, cfg = (
        w.base.initialize(ctx, "H60", "joint") if arm == "H60" else w.paired(ctx, arm)
    )
    s = cfg["seed"]
    folder = (w.base.OUTPUT if arm == "H60" else w.OUTPUT) / str(s) / arm
    init = w.rf.old.state_digest(model)
    state, row = w.rf.load_checkpoint(folder, cfg)
    model.load_state_dict(state)
    probes = row["probes"]
    if (
        cfg != read(folder / "config.json")
        or model.field != 517 + 4 * w.RADII[arm]
        or model.local.conv1.weight[:, 12:].count_nonzero()
        or len(probes) != 5
        or abs(probes[0]["loss"] - cfg["warm_loss"]) > 1e-6
        or probes[-1]["views"] != cfg["views"]
        or cfg["sv"]
        or cfg["od_input"] != "head"
    ):
        raise ValueError(f"Invalid control {folder}")
    raw = cv.read_scores(folder / "val_scores.csv")
    result = cv.val.evaluate(dict(zip(cv.val.ids, raw, strict=True)))
    for k, v in result.items():
        np.testing.assert_allclose(v, row["validation"][k], rtol=0, atol=1e-9)
    summary = dict(
        initial=init,
        warm=cfg["warm_sha256"],
        schedule=cfg["schedule_sha256"],
        attn=cfg["attn_init_sha256"],
        val=result,
        checkpoint=row["checkpoint_sha256"],
        probes=probes,
        od_slope=model.od_slope.item(),
        timing=event_stats(folder, row),
    )
    return folder, summary, raw


def trained(cv, include_test):
    meta, paths, val_raw = {}, {}, {}
    for s in SEEDS:
        ctx = w.base.prepare(s)
        for a in ARMS:
            k = f"{a}_{s}"
            paths[a, s], meta[k], val_raw[a, s] = endpoint(ctx, a, cv)
        for a in w.NEW:
            ref, target = meta[f"H60_{s}"], meta[f"{a}_{s}"]
            if any(
                target[key] != ref[key]
                for key in ("initial", "warm", "schedule", "attn")
            ):
                raise ValueError(f"Unpaired start {s} {a}")
            for p, q in zip(target["probes"], ref["probes"], strict=True):
                if any(
                    p[key] != q[key] for key in ("step", "views", "pairs", "charts")
                ):
                    raise ValueError(f"Probe mismatch {s} {a}")
    result = dict(
        endpoints=meta, validation=score_split(cv.val, cv.frames, val_raw, cv)
    )
    if include_test:
        ds = p4.evaluation("test")
        frames = np.array([ctx[0].frames[i] for i in ds.ids])
        test_raw = {}
        for (a, s), folder in paths.items():
            ref = meta[f"{a}_{s}"]
            info = read(folder / "test_meta.json")
            path = folder / "test_scores.csv"
            if (
                info["seed"] != s
                or info["arm"] != a
                or info["charts"] != len(ds.ids)
                or info["checkpoint_sha256"] != ref["checkpoint"]
                or info["od_slope"] != ref["od_slope"]
                or info["test_scores_sha256"] != digest(path)
            ):
                raise ValueError(f"Invalid test export {path}")
            ref.update(test=info)
            df = pd.read_csv(path, float_precision="round_trip").set_index(
                "beatmap_id", verify_integrity=True
            )
            np.testing.assert_array_equal(df.loc[ds.ids, "n_frames"], frames)
            test_raw[a, s] = ds.vector(df.score.to_dict())
        result["test"] = score_split(ds, frames, test_raw, cv, val_raw)
    return result


def two_member(ds, raw, slopes):
    """Hold both member pools fixed. Change only the pairing of the seeds."""
    logits = {
        (a, s): slopes[f"{a}_{s}"] * (score[ds.ib] - score[ds.ia])
        for (a, s), score in raw.items()
    }

    def nll(z):
        return float(np.average(np.logaddexp(0.0, z) - ds.y * z, weights=ds.weight))

    ref = np.mean([nll(logits["H60", s]) for s in SEEDS])
    out = {}
    for a in ARMS:
        out[a] = {}
        for same in (True, False):
            pairs = [
                (logits["H60", s], logits[a, t])
                for s in SEEDS
                for t in SEEDS
                if (s == t) == same
            ]
            loss = np.mean([nll((x + y) * 0.5) for x, y in pairs])
            disagree = np.mean(
                [
                    np.average(np.sign(x) != np.sign(y), weights=ds.weight)
                    for x, y in pairs
                ]
            )
            out[a]["matched" if same else "different"] = dict(
                nll=loss, gain=ref - loss, disagree=disagree
            )
    return out


def score_split(ds, frames, raw, cv, calibration=None):
    if ds.split == "test" and calibration is None:
        raise ValueError("Calibration must be supplied from val")
    calraw = raw if calibration is None else calibration
    summary = {}
    for mode in ("single", "ensemble"):
        pred, betas = {}, {}
        for a in ARMS:
            for s in SEEDS if mode == "single" else ["mean"]:

                def vector(data):
                    return (
                        data[a, s]
                        if s != "mean"
                        else np.mean([data[a, i] for i in SEEDS], axis=0)
                    )

                cal = vector(calraw)
                beta = cv.val.evaluate(dict(zip(cv.val.ids, cal, strict=True)))["beta"]
                scores = vector(raw)
                correct = (np.sign(scores[ds.ib] - scores[ds.ia]) + 1) / 2 == ds.y
                pred[a, s] = ds.losses(scores, beta), correct
                betas[f"{a}_{s}"] = beta
        summary[mode] = metrics(ds, frames, ARMS, pred)
        summary[mode]["slopes"] = betas
        if mode == "single":
            summary["logit_pairs"] = two_member(ds, raw, betas)
    return summary


def show(name, table):
    for group in ("all", "both_long", "zero", "both_long_zero"):
        item = table[group]
        print(
            name,
            group,
            " ".join(f"{a} {d['nll']:.6f}" for a, d in item["points"].items()),
            "ACC",
            ",".join(f"{d['acc']:.4f}" for d in item["points"].values()),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--replay-only", action="store_true")
    flags.add_argument("--swap-only", action="store_true")
    flags.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cv = CalibrationCV()
    if args.swap_only:
        replay(cv)
        report = {a: replay(cv, a) for a in w.NEW}
        w.train.dump(OUT / "swap.json", report)
        for a, rows in report.items():
            show(a, rows["oof_adjusted"])
        common = common_window(cv)
        w.train.dump(OUT / "common.json", common)
        for mode, rows in common.items():
            show(mode + " global", rows["global"])
    elif args.replay_only:
        report = replay(cv)
        w.train.dump(OUT / "replay.json", report)
        for k in ("frozen", "oof_adjusted"):
            show(k, report[k])
    else:
        report = trained(cv, not args.validation_only)
        w.train.dump(
            OUT / ("validation.json" if args.validation_only else "trained.json"),
            report,
        )
        for k in ("validation", "test"):
            if k in report:
                for mode in ("single", "ensemble"):
                    show(k + " " + mode, report[k][mode])


if __name__ == "__main__":
    main()
