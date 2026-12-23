"""Paired seed-0 HA validation audit for one long decay vs two restarts.

python -B scripts/cnn_sv35_augment_long_summary.py --json

Each published network receives a separate family-held-out calibration on
validation. Fixed-sample and full training losses always use beta=1. Late
means average checkpoint losses equally, including the nominal 600k point.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_augment_extension_summary as ext  # noqa: E402
from scripts import cnn_sv35_augment_probe as probe  # noqa: E402
from scripts.cnn_sv35_seed_tail import rate  # noqa: E402
from scripts import master_table_fixed180 as bt  # noqa: E402

p4, study = ext.p4, ext.study
ROOT = ext.ROOT.parent
ARMS = ("restart", "long")
KEYS = (50, 62, 70)


def training_data():
    rows = p4.load_records("train")
    ids = sorted(map(int, rows.beatmap_id.unique()))
    pairs = bt.pairs(rows, {k: i for i, k in enumerate(ids)})
    weights = bt.weights("record", pairs["pn"], pairs["n_players"])
    if len(weights) != p4.manifest()["coverage"]["train"]["pairs"]:
        raise ValueError("Unexpected training population")
    return ids, pairs, weights


def train_metrics(path, train, plan):
    ids, pairs, weights = train
    table = pd.read_csv(path / "train_scores.csv", float_precision="round_trip")
    scores = table.set_index("beatmap_id", verify_integrity=True)["score"]
    np.testing.assert_array_equal(sorted(scores.index), ids)
    x = scores.loc[ids].to_numpy()
    if not np.isfinite(x).all():
        raise ValueError(f"Invalid training scores at {path}")
    full = probe.loss(x[pairs["ib"]] - x[pairs["ia"]], pairs["y"], weights)
    return full, probe.sample_loss(plan[:256], scores.to_dict())


def baseline_probe(root, parent, step, views, sample):
    path = root / "curves/probe0.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    row, = [r for r in rows if r["code"] == "HA" and r["stage"] == "joint"]
    ext.require(row, path, seed=0, views=views, sha=ext.sha(parent / "final.pt"),
                pairs=p4.manifest()["coverage"]["train"]["pairs"])
    if not all(np.isfinite(row[k]) and row[k] >= 0 for k in ("first256", "train")):
        raise ValueError("Invalid HA starting probe")
    return dict(step=step, views=views, loss=row["first256"], **sample), row["train"]


def long_config(first, second, plan):
    """Derive all 23 internal steps from the audited control, including its restart boundary."""
    n, offset = first["steps"], first["offset"]
    if (offset, n, second["offset"], second["steps"]) != (5326, 3554, 8880, 3554):
        raise ValueError("Unmatched seed-0 control")
    schedule = {**ext.milestones(n, 50), n: 50,
                **{n+i: k for i, k in ext.milestones(n, 70).items()}}
    return dict(first, target=70, recipe="joint-lower-long", steps=2*n,
                views=first["views"]+second["views"], total_views=second["total_views"],
                plan=ext.plan_digest(plan[offset:offset+2*n]), through=second["through"],
                script=ext.sha(p4.ROOT / "scripts/cnn_sv35_augment_long.py"), runner=first["script"],
                intermediate=list(schedule), milestones={str(i): k for i, k in schedule.items()})


def verify_publication(path, cfg, row):
    """A local copy may be in flight. Reject changed files, report absent ones."""
    if row is None:
        return False
    files = {"val_scores.csv", "train_scores.csv", "final.pt"}
    for i in cfg["intermediate"]:
        files.update(f"step{i}/{name}" for name in ("val_scores.csv", "metrics.json", "snapshot.pt"))
    if row["config"] != cfg or set(row["files"]) != files:
        raise ValueError(f"Unexpected publication at {path}")
    if all((path / f).is_file() for f in files):
        ext.verify_endpoint(path, row)
        return True
    for f in files:
        if (path / f).is_file() and ext.sha(path / f) != row["files"][f]:
            raise ValueError(f"Changed file {path/f}")
    return False


def optimizer_report(path, complete):
    """Independently check the saved step counts, rates and published weights."""
    checkpoint = path / "latest.pt"
    if not checkpoint.is_file() and not complete:
        return None
    cp = ext.checkpoint(path, "latest.pt")
    cfg = ext.read(path / "config.json")
    i, n = cp["step"], cfg["steps"]
    if cp["config"] != cfg or not 0 < i <= n:
        raise ValueError("Optimizer and training plan disagree")
    if complete:
        if i != n:
            raise ValueError("Incomplete optimizer snapshot")
        torch.testing.assert_close(cp["model"], ext.checkpoint(path)["model"], rtol=0, atol=0)
    opt = cp["optimizer"]
    if {int(t["step"]) for t in opt["state"].values()} != {i}:
        raise ValueError("Unexpected AdamW step count")
    mult = rate("joint", "lower", i-1, n)
    groups = opt["param_groups"]
    np.testing.assert_allclose([g["lr"]/g["base_lr"] for g in groups], mult, atol=1e-12, rtol=0)
    return dict(step=i, multiplier=mult, rates=sorted({g["lr"] for g in groups}),
                sha256=ext.sha(checkpoint))


def collect(cv, root):
    spec = p4.manifest()["plans"]["0"]
    cut, count = spec["end"]
    n = cut-spec["warm"][0]
    plan = p4.training_plan(0, 800000)
    draws = np.r_[0, np.cumsum([len(x[1]) for x in plan])]
    if (len(plan) < cut+2*n or ext.plan_digest(plan[:cut]) != spec["sha256"]
            or draws[cut] != count):
        raise ValueError("Incorrect training schedule")
    sample = dict(pairs=int(draws[256]), charts=len({i for x in plan[:256] for i in x[0]}))
    train = training_data()
    parent = root / "HA/0/joint"
    base = ext.audit.endpoint(cv, root, "HA", 0)
    initial, full = baseline_probe(root, parent, cut, count, sample)
    points = {arm: {} for arm in ARMS}
    losses = {}
    dan = ext.audit.CalibrationCV()
    dan.val = p4.evaluation("val", dan=True)
    if dan.val.ids != cv.val.ids:
        raise ValueError("Mismatched chart order in the secondary metric")
    dan.folds = {"family": list(ext.audit.make_folds(dan.val, dan.family, "family", dan.fold_seed))}
    dan.masks = study.duration_masks(dan.val, dan.frames)

    def add(arm, k, step, scores, train_probe, provisional, train_nll=None, full_probe=None):
        if str(k) in points[arm]:
            raise ValueError(f"Repeated {arm} point {k}")
        key = f"{arm}@{k}"
        loss = losses[key] = ext.measure(cv, {0: scores})[0]
        nll, duration = ext.averages(cv, loss)
        row = dict(step=step, global_step=train_probe["step"], views=train_probe["views"],
                   nll=nll, duration=duration, train_probe=train_probe, train=train_nll,
                   probe_from_full=full_probe, provisional=provisional)
        if k in (30, *KEYS):
            secondary = ext.measure(dan, {0: scores})[0]
            row["dan_nll"] = float(np.average(secondary, weights=dan.val.weight))
            row["dan_pairs"] = len(secondary)
        points[arm][str(k)] = row
        if arm == "long":
            ref = points["restart"][str(k)]
            for field in ("global_step", "views"):
                if row[field] != ref[field]:
                    raise ValueError(f"Unmatched {field} at {k}")

    add("restart", 30, n, base, initial, False, full, initial["loss"])
    losses["long@30"] = losses["restart@30"]
    points["long"]["30"] = dict(points["restart"]["30"])

    def stage(arm, path, cfg, result, complete):
        schedule = {int(i): k for i, k in cfg["milestones"].items()}
        for step, k in (*schedule.items(), (cfg["steps"], cfg["target"])):
            train_nll, full_probe = None, None
            if step == cfg["steps"]:
                names = ("val_scores.csv", "train_scores.csv", "final.pt")
                if result is None or not all((path / f).is_file() for f in names):
                    continue
                folder, info = path, result
                if not complete:
                    ext.verify_model(ext.checkpoint(path), cfg, info, path)
                train_nll, full_probe = train_metrics(path, train, plan)
            else:
                folder = path / f"step{step}"
                names = ("metrics.json", "snapshot.pt", "val_scores.csv")
                if not all((folder / f).is_file() for f in names):
                    continue
                info = ext.read(folder / "metrics.json")
            total = int(draws[cfg["offset"]+step])
            sample_loss = ext.verify_probe(folder, info, cfg, step, total, sample)
            if full_probe is not None:
                np.testing.assert_allclose(full_probe, sample_loss["loss"], atol=1e-6, rtol=0)
            add(arm, k, step, ext.validate_val(cv, folder, info), sample_loss, not complete,
                train_nll, full_probe)

    controls = []
    source = parent
    for j, target in enumerate((50, 70)):
        path = root / f"extension/{target}/0"
        row = ext.read(path / "result.json")
        cfg = row["config"]
        if (path / "config.json").exists() and ext.read(path / "config.json") != cfg:
            raise ValueError(f"Changed control config at {path}")
        ext.verify_config(path, cfg, 0, target, plan, cut+n*j, n, draws, source)
        ext.verify_endpoint(path, row)
        stage("restart", path, cfg, row, True)
        controls.append(cfg)
        source = path

    path = root / "long_cosine/70/0"
    row = ext.read(path / "result.json") if (path / "result.json").exists() else None
    cfg = ext.read(path / "config.json") if (path / "config.json").exists() else None
    if cfg is None and row is not None:
        cfg = row["config"]
    if cfg is not None:
        expected = long_config(*controls, plan)
        if cfg != expected:
            diff = sorted(k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k))
            raise ValueError(f"Long schedule or training identity mismatch at {path} {diff}")
        complete = verify_publication(path, cfg, row)
        stage("long", path, cfg, row, complete)
    return points, losses


def contrasts(cv, losses, comparisons):
    """Use paired losses with the same held-out slopes even in the six duration cells."""
    ds = cv.val
    out = {f"{a}-{b}": dict(duration={}, duration_account95={}, duration_leave_family={})
           for a, b in comparisons}
    for cell in ("all", *study.CELLS):
        mask = cv.masks[cell]
        weight = ds.weight[mask]
        values = {name: loss[mask] for name, loss in losses.items()}
        ci = study.account_intervals(ds.account[mask], weight, values, comparisons, study.DRAWS)
        loo = study.leave_family(cv.family[ds.ia[mask]], cv.family[ds.ib[mask]], weight, values, comparisons)
        for a, b in comparisons:
            key = f"{a}-{b}"
            row = out[key]
            delta = float(np.average(values[a]-values[b], weights=weight))
            if cell == "all":
                row.update(delta=delta, account95=ci[key], leave_family=loo.get(key))
            else:
                row["duration"][cell] = delta
                row["duration_account95"][cell] = ci[key]
                row["duration_leave_family"][cell] = loo.get(key)
    return out


def analyze(cv, points, losses):
    expected = sorted(map(int, points["restart"]))
    missing = [k for k in expected if str(k) not in points["long"]]
    duration = {k: dict(pairs=int(cv.masks[k].sum()),
                        share=float(cv.val.weight[cv.masks[k]].sum()/cv.val.weight.sum()))
                for k in study.CELLS}
    measures = {"HA@30": losses["restart@30"]}
    for arm in ARMS:
        for k in KEYS:
            key = f"{arm}@{k}"
            if key in losses:
                measures[key] = losses[key]
    comparisons = list(combinations(reversed(measures), 2))
    for k in expected:
        if k != 30 and k not in KEYS and k not in missing:
            names = (f"long@{k}", f"restart@{k}")
            comparisons.append(names)
            measures.update({name: losses[name] for name in names})

    # Keep the incomplete-arm means descriptive. Paired differences use only
    # checkpoints present in both arms, with equal weight per checkpoint.
    targets = [k for k in expected if k >= 60]
    common = [k for k in targets if k not in missing]
    late = {}
    for arm in ARMS:
        budgets = [k for k in targets if str(k) in points[arm]]
        rows = [points[arm][str(k)] for k in budgets]
        late[arm] = dict(
            budgets=budgets, complete=budgets == targets,
            nll=float(np.mean([r["nll"] for r in rows])) if rows else None,
            train_probe=float(np.mean([r["train_probe"]["loss"] for r in rows])) if rows else None,
            provisional=any(r["provisional"] for r in rows),
        )
        if common:
            measures[f"{arm}@late"] = np.mean([losses[f"{arm}@{k}"] for k in common], axis=0)
    if common:
        comparisons.append(("long@late", "restart@late"))
    paired = contrasts(cv, measures, comparisons)
    late["paired"] = None
    if common:
        late["paired"] = dict(
            paired.pop("long@late-restart@late"), budgets=common, complete=common == targets,
            train_probe_delta=float(np.mean([points["long"][str(k)]["train_probe"]["loss"]
                                             - points["restart"][str(k)]["train_probe"]["loss"]
                                             for k in common])),
        )
    return dict(protocol=p4.PROTOCOL, seed=0, pairs=len(cv.val.y),
                train_pairs=p4.manifest()["coverage"]["train"]["pairs"],
                folds=ext.audit.N_FOLDS, fold_seed=cv.fold_seed, draws=study.DRAWS,
                duration=duration, expected=expected, missing=missing,
                complete=not missing and not any(p["provisional"] for p in points["long"].values()),
                points=points, paired=paired, late_mean=late)


def summarize(root=ROOT):
    cv = ext.audit.CalibrationCV()
    result = analyze(cv, *collect(cv, Path(root)))
    result["optimizer"] = optimizer_report(Path(root) / "long_cosine/70/0", result["complete"])
    return result


def display(data):
    print(data["protocol"], "HA seed 0", data["pairs"], "validation pairs, OOF family calibration")
    print("budget   views  restart   long     delta   probe-R   probe-L   * provisional")
    restart, long = (data["points"][arm] for arm in ARMS)
    for budget in data["expected"]:
        r = restart[str(budget)]
        row = long.get(str(budget))
        a = f"{budget:>4} {r['views']:>8} {r['nll']:.6f}"
        if row:
            print(a, f"{row['nll']:.6f} {row['nll']-r['nll']:+.6f}",
                  f"{r['train_probe']['loss']:.6f} {row['train_probe']['loss']:.6f}",
                  "*" if row["provisional"] else "")
        else:
            print(a, "       -         -", f"{r['train_probe']['loss']:.6f}        -")
    for k in KEYS:
        key = f"long@{k}-restart@{k}"
        if key in data["paired"]:
            item = data["paired"][key]
            print(key, "delta", item["delta"], "account 95%", item["account95"],
                  "leave one family out", item["leave_family"])
    for arm in ARMS:
        print(arm, "late mean", data["late_mean"][arm])
    print("Missing long checkpoints", data["missing"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = summarize(args.root)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
