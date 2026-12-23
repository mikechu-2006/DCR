"""A995/SV35 validation of frozen Old90 readouts at a=0.4.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -Bu scripts/cnn_sv35_khead_eval.py

Each <root>/<seed>/scores.npz has integer chart ids, the original base difficulty
and one vector per readout. Old90 supplies the same frozen u to every readout.
Only validation records are used. Partial runs are explicitly marked as such.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_eval as old  # noqa: E402
from scripts.master_table_fixed180 import player_spearman  # noqa: E402

ROOT = old.p4.RUN_DIR / "khead"
SEEDS = (0, 1, 2)
DRAWS = old.budget.ha.study.DRAWS


def load_scores(root, ids, seed, layers=False):
    folder = old.folder("Old90", seed)
    meta = old.read(folder / "result.json")
    original = old.sha(folder / "val_scores.csv")
    if original != meta["files"]["val_scores.csv"] or meta["config"]["seed"] != seed:
        raise ValueError(f"Old90 validation archive changed for seed {seed}")
    base, u = old.audit.predictions(folder, ids, "val")
    path = root / str(seed) / "scores.npz"
    report = old.read(path.parent / "report.json")
    here = Path(__file__).parent
    if (report["scores"] != old.sha(path) or report["seed"] != seed
            or report["model"] != meta["files"]["final.pt"]
            or report["train_pairs"] != meta["config"]["total_views"]
            or report["source"] != old.sha(here / "cnn_sv35_khead_train.py")
            or report["cache_source"] != old.sha(here / "cnn_sv35_khead_cache.py")):
        raise ValueError(f"Wrong readout files for seed {seed}")
    with np.load(path, allow_pickle=False) as archive:
        names = set(archive.files)
        if not {"ids", "base"} < names or len(names) != len(archive.files):
            raise ValueError(f"Expected ids, base and at least one named readout in {path}")
        if names - {"base", "ids"} != set(report["arms"]):
            raise ValueError("Readout names differ from training report")
        chart_ids = archive["ids"]
        if chart_ids.shape != base.shape or chart_ids.dtype.kind not in "iu":
            raise ValueError(f"Expected a vector of validation chart ids in {path}")
        order = np.argsort(chart_ids)
        np.testing.assert_array_equal(chart_ids[order], ids)
        scores = {}
        for arm in ["base", *sorted(names - {"base", "ids"})]:
            d = archive[arm]
            if d.shape != base.shape or d.dtype.kind != "f" or not np.isfinite(d).all():
                raise ValueError(f"Invalid {arm} scores in {path}")
            scores[arm] = np.stack((d[order].astype(float), u))
        np.testing.assert_allclose(scores["base"][0], base, rtol=0, atol=1e-6)
        scores["base"][0] = base
    files = dict(scores=old.sha(path), val_scores=original, model=meta["files"]["final.pt"])
    if layers:
        scores = {arm:scores[arm] for arm in ("base","linear")}
        report = old.read(path.parent / "layers.json")
        more = path.parent / "layers.npz"
        if (report["scores"] != old.sha(more) or report["seed"] != seed
                or report["sha"] != files["model"]
                or report["trainer"] != old.sha(here / "cnn_sv35_khead_train.py")
                or report["source"] != old.sha(here / "cnn_sv35_khead_layers.py")):
            raise ValueError("Mismatched layer reports")
        with np.load(more, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["ids"][order], ids)
            if set(archive.files) != set(report["arms"]) | {"ids"}:
                raise ValueError("Unmatched layers")
            for arm in sorted(report["arms"]):
                d = archive[arm]
                if d.shape != base.shape or not np.isfinite(d).all():
                    raise ValueError(arm)
                scores[arm] = np.stack((d[order].astype(float),u))
        files["layers"] = report["scores"]
    return scores, files


def paired(ds, family, values, arms, metrics):
    comparisons = [(f"{a}.{k}", f"base.{k}") for a in arms if a != "base" for k in metrics]
    for left, right in [('post4','pre4'), ('post4','mlp4'), ('post4','linear'),
                        ('post8','linear'), ('mlp32','linear'), ('flat64','mean64'),
                        ('stem','linear'), ('block6','linear'), ('attention','linear'),
                        ('neighbor','linear'),('crosslayer','linear'),('crosslayer','neighbor')]:
        if left in arms and right in arms:
            comparisons.extend((f"{left}.{k}", f"{right}.{k}") for k in metrics)
    return old.ev.paired(ds, family, np.ones(len(ds.y), bool), values, comparisons, DRAWS)


def summarize(root, seeds=None, layers=False):
    if seeds is None:
        seeds = [s for s in SEEDS if (root / str(s) / "scores.npz").is_file()]
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds).issubset(SEEDS):
        raise ValueError(f"Expected one or more distinct seeds from {SEEDS} in {root}")
    ds = old.p4.evaluation("val")
    dan = old.p4.evaluation("val", dan=True)
    np.testing.assert_array_equal(dan.ids, ds.ids)
    family = old.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
    reference = old.read(old.OUT / "val_fit.json")["modes"]
    result = dict(protocol=old.p4.PROTOCOL, split="val", scale=.4, weights="record",
                  calibration="family-5-fold-sat", draws=DRAWS, seeds=list(seeds),
                  complete=set(seeds) == set(SEEDS), script=old.sha(__file__),
                  files={}, members={})
    members = {}
    for seed in seeds:
        s = str(seed)
        members[s], result["files"][s] = load_scores(root, ds.ids, seed, layers)
    arms = list(members[str(seeds[0])])
    if any(list(scores) != arms for scores in members.values()):
        raise ValueError("Mismatched readout names across seeds")

    # Average only the metrics in the single-model comparison. The ensemble
    # instead averages both scores before its own out-of-fold calibration.
    single = list(members)
    members["ensemble"] = {arm: np.mean([members[s][arm] for s in single], axis=0) for arm in arms}
    for mode, keys in (("single", single), ("ensemble", ["ensemble"])):
        if mode == "ensemble" and len(single) == 1:
            result["members"]["ensemble"] = result["members"][single[0]]
            result["ensemble"] = result["single"]
            continue
        full_fields, dan_fields, spearman = {}, {}, {}
        for s in keys:
            values, _, _ = old.budget.validate(ds, family, members[s])
            member = result["members"][s] = {}
            for arm, (d, _) in members[s].items():
                diff = d[dan.ib] - d[dan.ia]
                dan_acc = ((1 + np.sign(diff)) / 2 == dan.y).astype(float)
                rho = float(player_spearman(d, ds.rows, ds.pos)[0])
                metrics = member[arm] = dict(
                    nll=float(np.average(values[arm + ".sat"], weights=ds.weight)),
                    acc=float(np.average(values[arm + ".acc"], weights=ds.weight)),
                    spearman=rho, dan_acc=float(np.average(dan_acc, weights=dan.weight)))
                if arm == "base" and (s != "ensemble" or result["complete"]):
                    baseline = reference["full"]["members"][s]["means"]
                    np.testing.assert_allclose(
                        [metrics["nll"], metrics["acc"], metrics["dan_acc"]],
                        [baseline["Old90.sat"], baseline["Old90.acc"],
                         reference["dan"]["members"][s]["means"]["Old90.acc"]],
                        rtol=0, atol=1e-10)
                for k in ("sat", "acc"):
                    name = f"{arm}.{k}"
                    full_fields[name] = full_fields.get(name, 0) + values[name] / len(keys)
                name = arm + ".acc"
                dan_fields[name] = dan_fields.get(name, 0) + dan_acc / len(keys)
                spearman[arm] = spearman.get(arm, 0.) + rho / len(keys)
            print(s, "OOF NLL", {a: round(member[a]["nll"], 6) for a in arms}, flush=True)
        result[mode] = dict(full=paired(ds, family, full_fields, arms, ("sat", "acc")),
                            dan=paired(dan, family, dan_fields, arms, ("acc",)),
                            spearman=spearman)
    if result["complete"]:
        np.testing.assert_allclose(result["ensemble"]["full"]["metrics"]["base.sat"],
                                   .489187, rtol=0, atol=5e-7)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--layers", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    args = parser.parse_args()
    os.umask(0o077)
    report = summarize(args.root, args.seeds, args.layers)
    output = args.root / ("layers_summary.json" if args.layers else "summary.json")
    old.ev.write(output, report)
    print("Complete" if report["complete"] else "Partial", report["seeds"], output)
