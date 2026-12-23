"""Validation trajectories for fixed and train-plateau M. Train drives the scheduler.

The separate monitor chooses snapshots for a secondary held-family comparison.
The minimum on all validation records is reported only as a descriptive statistic.
"""

from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_adaptive as adaptive  # noqa: E402
from scripts import cnn_sv35_oracle_archive as archive  # noqa: E402
from scripts import cnn_sv35_oracle_compare as comp  # noqa: E402
from scripts import cnn_sv35_seed_scheduler_summary as sched  # noqa: E402

job, ctrl = adaptive.job, comp.ctrl
OUT = comp.ROOT / "summary_adaptive"


def evaluation(cv, held, mask, folder):
    report = job.read(folder / "result.json")
    if not job.check(folder, report["config"]):
        raise ValueError("Missing prediction data")
    score = ctrl.validate_val(cv, folder, report)
    ds = cv.val
    select, monitor, _ = mask
    delta = (score[ds.ib] - score[ds.ia])[monitor]
    y, w = ds.y[monitor], ds.weight[monitor]
    beta = sched.cal.fit_slope(delta, y, w)
    z = delta * beta
    losses = cv.crossfit(score, include_length=False)
    held_family = held.crossfit(score[~select], include_length=False)
    pairs = dict(oof=losses["global_loss"], held=held_family["global_loss"])
    # Post hoc sensitivity for the family identified by the 300k comparison.
    touch = (cv.family[ds.ia] == 623951) | (cv.family[ds.ib] == 623951)
    if touch.sum() != 8224:
        raise ValueError("Unexpected chart families")
    return dict(
        oof=comp.avg(pairs["oof"], ds.weight),
        kai=comp.avg(pairs["oof"][touch], ds.weight[touch]),
        without_kai=comp.avg(pairs["oof"][~touch], ds.weight[~touch]),
        accuracy=comp.avg(losses["correct"], ds.weight),
        raw=report["unscaled"]["nll"],
        beta=report["val"]["beta"],
        monitor=comp.avg(np.logaddexp(0, z) - y * z, w),
        held=comp.avg(pairs["held"], held.val.weight),
    ), pairs


def choices(frame, complete):
    """Declare the full-val minimum descriptive only."""
    selected = {}
    common = min(frame.groupby("arm").pairs.max())
    for arm, part in frame.groupby("arm"):
        for label, idx in (
            ("warm", part.index[0]),
            ("last" if complete[arm] else "latest", part.index[-1]),
            ("same_budget", part[part.pairs == common].index[0]),
            ("lowest_train", part.train.idxmin()),
            ("lowest_val_descriptive", part.oof.idxmin()),
            ("monitor_chosen", part.monitor.idxmin()),
        ):
            selected[arm + "_" + label] = idx
        at30 = part[part.pairs == job.base.schedules()[adaptive.SEED][1][1]]
        if len(at30):
            selected[arm + "_adaptive30"] = at30.index[0]
    return selected


def contrast(cv, values, pairs, population):
    ds = cv.val
    ci = comp.study.account_intervals(
        ds.account, ds.weight, values, pairs, comp.study.DRAWS
    )
    sensitivity = comp.study.leave_family(
        cv.family[ds.ia], cv.family[ds.ib], ds.weight, values, pairs
    )
    return [
        dict(
            population=population,
            model=a,
            reference=b,
            delta=comp.avg(values[a] - values[b], ds.weight),
            account_lo=ci[a + "-" + b][0],
            account_hi=ci[a + "-" + b][1],
            **sensitivity[a + "-" + b],
        )
        for a, b in pairs
    ]


def summarize(partial=False):
    cv = ctrl.CalibrationCV()
    mask = sched.run.regions(cv.val)
    held = sched.holdout_cv(cv, mask)
    rows, arrays, complete = [], [], {}
    for arm in ("bt", "soft"):
        base = adaptive.ROOT / arm
        folder = base / "adaptive"
        trace = job.read(folder / "trace.json")
        complete[arm] = (folder / "completed.json").is_file() and trace["records"][-1][
            "policy"
        ]["stopped"]
        if not partial and not complete[arm]:
            raise ValueError(f"Run active: {arm}")
        for i, rec in enumerate(trace["records"]):
            step = rec["step"]
            path = folder / f"step{step}" if i else base / "warm"
            if i and rec["result"] != job.train.digest(path / "result.json"):
                raise ValueError("Mismatched record and checkpoint")
            stats, losses = evaluation(cv, held, mask, path)
            arrays.append(losses)
            rows.append(
                dict(
                    arm=arm,
                    step=step,
                    pairs=rec["pairs"],
                    train=rec["train"],
                    rate=rec.get("rate"),
                    next_rate=adaptive.RATES[rec["policy"]["level"]],
                    stale=rec["policy"]["stale"],
                    clip=rec.get("clip"),
                    norm=rec.get("mean_norm"),
                    seconds=rec.get("seconds", 0),
                    **stats,
                )
            )
    frame = pd.DataFrame(rows)
    pick = choices(frame, complete)
    selected = frame.loc[list(pick.values())].copy()
    selected.index = list(pick)
    vec = {k: arrays[i] for k, i in pick.items()}
    fixed = (
        pd.read_csv(comp.ROOT / "summary_full/details.csv")
        .query("seed==0")
        .set_index("model")
    )
    for arm in ("bt", "soft"):
        src = archive.ROOT / "0" if arm == "bt" else adaptive.ROOT / "soft" / "full"
        key = arm + "_fixed30"
        metrics, vec[key] = evaluation(cv, held, mask, src)
        raw = fixed.loc[arm + "_full"]
        np.testing.assert_allclose(raw.oof, metrics["oof"], rtol=0, atol=1e-12)
        selected.loc[key] = dict(
            arm=arm, step=raw.steps, pairs=raw.pairs, train=raw.train, **metrics
        )
    comparisons = [
        ("soft_same_budget", "bt_same_budget"),
        ("soft_lowest_train", "bt_lowest_train"),
    ]
    late = []
    if all(complete.values()):
        comparisons.append(("soft_last", "bt_last"))
    for arm in complete:
        last = arm + ("_last" if complete[arm] else "_latest")
        fixed = arm + "_fixed30"
        comparisons.extend([(last, fixed), (arm + "_lowest_train", fixed)])
        if arm + "_adaptive30" in pick:
            comparisons.extend(
                [(arm + "_adaptive30", fixed), (last, arm + "_adaptive30")]
            )
            if (
                selected.loc[arm + "_same_budget", "pairs"]
                < selected.loc[last, "pairs"]
            ):
                comparisons.extend(
                    [
                        (arm + "_same_budget", arm + "_adaptive30"),
                        (last, arm + "_same_budget"),
                    ]
                )
        late.extend([(arm + "_monitor_chosen", last), (arm + "_monitor_chosen", fixed)])
    late.append(("soft_monitor_chosen", "bt_monitor_chosen"))
    delta = contrast(cv, {k: v["oof"] for k, v in vec.items()}, comparisons, "oof")
    delta += contrast(held, {k: v["held"] for k, v in vec.items()}, late, "held")
    dest = OUT if not partial else OUT / "partial"
    dest.mkdir(exist_ok=True, parents=True)
    selected.index.name = "selection"
    frame.to_csv(dest / "trajectory.csv", index=False)
    selected.to_csv(dest / "snapshots.csv")
    pd.DataFrame(delta).to_csv(dest / "contrasts.csv", index=False)
    job.train.dump(
        dest / "metadata.json",
        dict(
            complete=complete,
            script=job.train.digest(__file__),
            seed=adaptive.SEED,
            monitor_pairs=int(mask[1].sum()),
            held_pairs=len(held.val.y),
            val_pairs=len(cv.val.y),
        ),
    )
    print(
        selected[["pairs", "train", "oof", "raw", "accuracy", "monitor", "held"]]
        .round(6)
        .to_string()
    )
    print(
        pd.DataFrame(delta)[
            ["population", "model", "reference", "delta", "account_lo", "account_hi"]
        ]
        .round(6)
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    summarize(parser.parse_args().partial)
