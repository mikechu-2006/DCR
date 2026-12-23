"""Compare 3 x 500k continued H60s with 5 x 300k and 3 x 300k on identical records."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_merge_summary as summary, cnn_sv35_cost as cost  # noqa: E402
from scripts import cnn_sv35_fivecurve as five, cnn_sv35_extra_seeds as extra  # noqa: E402

base, ROOT, OUT = summary.base, summary.ROOT, summary.OUT
job = summary.job


def budget(frames):
    rows = []
    arch = cost.architecture()
    for s in range(5):
        info = five.plan_info(s)
        (warm, _), (end, _) = info["warm"], info["end"]
        plan = base.p4.training_plan(s, 600000 if s < 3 else 300000)
        if job.train.plan_digest(plan[:end]) != info["sha256"]:
            raise ValueError("Mismatched prefix")
        parts = {"warm": plan[:warm], "joint": plan[warm:end]}
        if s < 3:
            parts["extra"] = plan[end : end + (end - warm)]
            row = job.read(ROOT / "continue" / ("solo" + str(s)) / "result.json")
            if job.train.plan_digest(parts["extra"]) != row["config"]["sha"]:
                raise ValueError("Mismatched extension")
        else:
            with extra.original_recipe(s):
                ctx = base.prepare(s)
                for arm, stage, path in [
                    ("S", "warm", "S/warm"),
                    ("H60", "joint", "H60"),
                ]:
                    model, cfg = base.initialize(ctx, arm, stage)
                    folder = ROOT / str(s) / path
                    if not (folder / "final.pt").exists() and stage == "joint":
                        continue
                    state, row = base.rf.load_checkpoint(folder, cfg)
                    model.load_state_dict(state)
                    if model.local.conv1.weight[:, 12:].count_nonzero():
                        raise ValueError("Inactive channels changed")
        for part, batches in parts.items():
            hybrid = part != "warm"
            counts = cost.totals(batches, frames, {"H60": 1371} if hybrid else {})
            detail = cost.training_row(arch, s, "H60" if hybrid else "S_warm", counts)
            rows.append(dict(phase=part, **detail))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "budget.csv", index=False)
    for label, f in (
        ("original", (df.seed < 3) & (df.phase != "extra")),
        ("three_long", df.seed < 3),
        ("five", df.phase != "extra"),
    ):
        print(
            label,
            int(df.comparisons[f].sum()),
            float(df.train_flash_estimate_flop[f].sum() / 1e15),
            flush=True,
        )


def comparison(val, test, frames):
    scores = [five.checked_scores(i, val, test, frames)[0] for i in range(5)]
    values = {"three": scores[:3], "five": scores}
    for key, arm in (("long", "solo"), ("restart", "mean")):
        cohort = []
        for s in range(3):
            folder = ROOT / "continue" / (arm + str(s))
            row = job.read(folder / "result.json")
            if (
                not job.check(folder, row["config"])
                or row["config"]["arm"] != arm
                or row["config"]["seed"] != s
            ):
                raise ValueError(folder)
            entry = {}
            for ds in (val, test):
                path = folder / (ds.split + "_scores.csv")
                if ds.split == "test":
                    meta = job.read(folder / "test_meta.json")
                    if meta["checkpoint_sha256"] != row["files"]["final.pt"] or meta[
                        "test_scores_sha256"
                    ] != five.digest(path):
                        raise ValueError(path)
                df = pd.read_csv(path, float_precision="round_trip").set_index(
                    "beatmap_id", verify_integrity=True
                )
                np.testing.assert_array_equal(
                    df.loc[ds.ids, "n_frames"], [frames[i] for i in ds.ids]
                )
                entry[ds.split] = ds.vector(df.score.to_dict())
            cohort.append(entry)
        values[key] = cohort
    losses = {d.split: {a: {} for a in ("raw", "logit")} for d in (val, test)}
    rows = []
    for cohort, inputs in values.items():
        weights = five.coefficients(val, np.array([v["val"] for v in inputs]))
        for method, coefs in weights.items():
            w = coefs[tuple(range(len(inputs)))]
            for ds in (val, test):
                pred = w @ np.stack([v[ds.split] for v in inputs])
                loss = ds.losses(pred, 1.0)
                losses[ds.split][method][cohort] = loss
                acc = (np.sign(pred[ds.ib] - pred[ds.ia]) + 1) / 2 == ds.y
                rows.append(
                    dict(
                        split=ds.split,
                        method=method,
                        group=cohort,
                        nll=np.average(loss, weights=ds.weight),
                        acc=np.average(acc, weights=ds.weight),
                    )
                )
    pairs = [
        ("long", "five"),
        ("long", "three"),
        ("restart", "long"),
        ("restart", "five"),
    ]
    intervals = {
        ds.split: {
            k: summary.paired_stats(ds, v, pairs) for k, v in losses[ds.split].items()
        }
        for ds in (val, test)
    }
    job.train.dump(OUT / "budget_intervals.json", intervals)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "budget_results.csv", index=False)
    print(table.round(7).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flops-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    frames = base.p4.ChartCache().frames
    budget(frames)
    if not args.flops_only:
        comparison(base.p4.evaluation("val"), base.p4.evaluation("test"), frames)


if __name__ == "__main__":
    main()
