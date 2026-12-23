"""Paired P4 validation of the 15-channel CNN, dilations and raw-chart skip."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_dan_eval import target_set  # noqa: E402
from scripts import cnn_context_summary as base, cnn_dan_train as old  # noqa: E402
from scripts.cnn_input_summary import masks_for_od  # noqa: E402

# The archived 14-input run hashed only the first 100k draws of the same plan.
PREFIX_DIGESTS = (
    "eaf6a537c42bb6bc852aab35230d0c5d7b98c19d1ea12041e9e495bc14a760f9",
    "04e3e709b5954e176d6abe237c1bf0c038360b8ebab8b0483aa16efe749caeae",
    "ff5b956b1527bd157fe9649710d596c52ff6bffdbc7aa59741b622d275e35ad8",
)
PURE = ("S", "M", "L", "XL")
HYBRIDS = ("H16", "R16", "H60", "R60")
FIELDS = dict(S=517, M=1601, L=6001, XL=12001, H16=1601, R16=1601, H60=6001, R60=6001)
BASELINE = ("no_tempo", "S")
INTERACTION = "(R60-H60)-(R16-H16)"
PAIRS = (("L", "S"), ("R60", "H60"), ("M", "S"), ("L", "M"), ("XL", "L"), ("XL", "S"), ("XL", "M"),
         ("R16", "H16"), ("R60", "R16"), ("H60", "H16"), ("R60", "L"), ("R60", "S"),
         ("H60", "L"), ("R16", "M"), ("H16", "M"), ("H16", "S"), ("R16", "S"), ("H60", "S"))


def differences(values):
    """Compute pairwise loss differences before any account or family resampling."""
    if "no_tempo" in values:
        return {"S-no_tempo": values["S"] - values["no_tempo"]}
    delta = {f"{a}-{b}": values[a] - values[b] for a, b in PAIRS if a in values and b in values}
    if "R60-H60" in delta and "R16-H16" in delta:
        delta[INTERACTION] = delta["R60-H60"] - delta["R16-H16"]
    return delta


def group_report(dataset, losses, mask):
    accounts, codes = np.unique(dataset.account[mask], return_inverse=True)
    weights = dataset.weight[mask]
    if not len(weights):
        raise ValueError("No eligible comparison in a required group")
    sample = SimpleNamespace(account=codes, weight=weights)
    subset = {key: np.array(rows)[:, mask] for key, rows in losses.items()}
    nll = {key: float(np.average(vals.mean(axis=0), weights=weights)) for key, vals in subset.items()}
    contrasts = {}
    for key, delta in differences(subset).items():
        row = base.paired_contrast(sample, delta, np.zeros(len(weights), dtype=bool))
        contrasts[key] = {k: row[k] for k in ("by_seed", "mean", "ci_95")}
    return dict(pairs=len(weights), accounts=len(accounts), share=float(weights.sum()/dataset.weight.sum()),
                weight=float(weights.sum()), nll=nll, contrasts=contrasts)


def load_row(directory, seed, arm, stage):
    row = json.loads((directory / "result.json").read_text())
    steps, views = base.data.SCHEDULES[seed][int(stage == "joint")]
    expected = dict(seed=seed, arm=arm, scale=.4, target=.965, precision="bf16", steps=steps, views=views,
                    objective="bt", power=2, budget=300000 if stage == "joint" else 100000,
                    val_scores_sha256=base.digest(directory / "val_scores.csv"),
                    checkpoint_sha256=base.digest(directory / "final.pt"))
    if arm == "no_tempo":
        expected.update(schedule_sha256=PREFIX_DIGESTS[seed], od_slope=0., max_frames=old.MAX_FRAMES)
    else:
        expected.update(stage=stage, schedule_sha256=base.data.PLAN_DIGESTS[seed],
                        channels=15, raw_channels=20 if arm.startswith("R") else 0, field=FIELDS[arm],
                        parameters=578273 if arm in HYBRIDS else 503489)
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{directory}: missing or invalid {key}")
    return row


def read_scores(directory, row, datasets, lengths, metrics, losses):
    path = directory / "val_scores.csv"
    ids = datasets["validation"].ids
    frame = pd.read_csv(path, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    if sorted(frame.index) != ids:
        raise ValueError(f"{path}: mismatched validation charts")
    frame = frame.loc[ids]
    n = frame.n_frames.to_numpy()
    if lengths is None:
        if not np.isfinite(n).all() or (n <= 0).any() or (n % 1 != 0).any():
            raise ValueError(f"{path}: invalid chart lengths")
        lengths = n.astype(np.int64)
    if not np.array_equal(n, lengths):
        raise ValueError(f"{path}: mismatched chart lengths")
    values = frame.score.to_dict()
    for name, dataset in datasets.items():
        measured = dataset.evaluate(values)
        for key, value in measured.items():
            if not np.isclose(row[name][key], value, rtol=1e-6, atol=1e-8):
                raise ValueError(f"{path}: failed to reproduce {name}/{key}")
        metrics[name][row["arm"]].append(measured)
        losses[name][row["arm"]].append(dataset.losses(dataset.vector(values), measured["beta"]))
    return lengths


def probe_curve(directory, row):
    points = row["probes"]
    steps = [p["step"] for p in points]
    views = [p["views"] for p in points]
    milestones = range(3) if row["stage"] == "warm" else range(2, 7)
    if (not steps or steps != sorted(set(steps)) or views != sorted(set(views))
            or [count // 50000 for count in views] != list(milestones)
            or steps[-1] != row["steps"] or views[-1] != row["views"]
            or not all(np.isfinite(p["loss"]) for p in points)):
        raise ValueError(f"{directory}: invalid training probe curve")
    return points


def fixed_probe_summary(runs, baseline, hybrids=HYBRIDS):
    """Retain exact sample counts and compare raw training loss on the shared probe."""
    stages = (("warm", ("S",)),) if baseline else (("warm", PURE), ("joint", PURE + hybrids))
    stages_out = {}
    for stage, arms in stages:
        matrix = {}
        points = []
        for seed, run in runs.items():
            curves = {arm: run["curves"][arm][stage] for arm in arms}
            grid = [(row["step"], row["views"]) for row in curves["S"]]
            for arm, curve in curves.items():
                if [(row["step"], row["views"]) for row in curve] != grid:
                    raise ValueError(f"Seed {seed} {stage}: mismatched probe schedule for {arm}")
                matrix.setdefault(arm, []).append([row["loss"] for row in curve])
            points.append(grid)
        values = {a: np.asarray(rows, dtype=float) for a, rows in matrix.items()}
        if stage == "joint":
            deltas = differences(values)
        else:
            deltas = {f"{a}-S": values[a]-values["S"] for a in arms if a != "S"}
        stages_out[stage] = dict(step_views_by_seed=points,
                                 mean_loss={a: rows.mean(0).tolist() for a, rows in values.items()},
                                 mean_delta={k: rows.mean(0).tolist() for k, rows in deltas.items()})
    return stages_out


def check_transfer(root, row, warm):
    """Require both GPU-specific S replays and the inserted model to agree exactly."""
    transfer = row["transfer"]
    seed = str(row["seed"])
    adapter = Path(__file__).with_name("cnn_rf_transfer.py")
    if (row["arm"] not in HYBRIDS or transfer["adapter_sha256"] != base.digest(adapter)
            or transfer["checkpoint"] != warm["checkpoint"] or transfer["source"] != warm["probes"][-1]
            or transfer["attention"] != row["attn_init_sha256"]
            or transfer["drift"] != transfer["local"]["loss"] - transfer["source"]["loss"]
            or row["warm_loss"] != transfer["local"]["loss"]
            or row["probes"][0] != dict(transfer["local"], score_sha256=transfer["score_sha256"])):
        raise ValueError("Mismatched destination replay")
    devices = set()
    for gpu in (0, 1):
        data = json.loads((root / f"resume_logs/preflight_{gpu}.json").read_text())
        if (data["gpu"] != gpu or any(data[k] != v for k, v in transfer["runtime"].items())
                or dict(data["starts"][seed], runtime=transfer["runtime"],
                        adapter_sha256=transfer["adapter_sha256"]) != transfer):
            raise ValueError("Unmatched GPU preflight")
        devices.add(data["uuid"])
    if len(devices) != 2:
        raise ValueError("Duplicate device replay")
    return transfer["local"]


def read_results(root, seeds, datasets, od_table, old_root=None, *, hybrids=HYBRIDS):
    baseline = old_root is not None
    if len(set(hybrids)) != len(hybrids) or not set(hybrids) <= set(HYBRIDS):
        raise ValueError("Expected distinct hybrid arms")
    if baseline and tuple(hybrids) != HYBRIDS:
        raise ValueError("Hybrid selection applies only to the 300k comparison")
    arms = BASELINE if baseline else PURE + tuple(hybrids)
    common = dict(split_sha256=base.digest(base.data.SPLIT), od_sha256=base.digest(od_table))
    if common["od_sha256"] != old.OD_DIGEST:
        raise ValueError("Unexpected OD table")
    metrics = {name: {a: [] for a in arms} for name in datasets}
    losses = {name: {a: [] for a in arms} for name in datasets}
    lengths, runs = None, {}
    for seed in seeds:
        run = runs[seed] = dict(scores={}, checkpoints={}, warm={}, curves={})
        new = root / str(seed)

        def check_new(directory, row):
            base.check_shared(directory, common, row, ("split_sha256", "cache_sha256", "od_sha256",
                                                       "max_frames", "train_sha256", "model_sha256",
                                                       "scaler", "stats_sha256", "sources"))
            base.check_shared(directory, run, row, ("init_sha256", "schedule_sha256"))
            if row["arm"] in HYBRIDS:
                base.check_shared(directory, common, row, ("attention_sha256",))
                base.check_shared(directory, run, row, ("attn_init_sha256",))
            elif row.get("attention_sha256") or row.get("attn_init_sha256"):
                raise ValueError(f"{directory}: unexpected attention in a pure CNN")

        for arm in (("S",) if baseline else PURE):
            directory = new / arm / "warm"
            row = load_row(directory, seed, arm, "warm")
            check_new(directory, row)
            run["warm"][arm] = dict(checkpoint=row["checkpoint_sha256"],
                                    dan=row["dan"], validation=row["validation"],
                                    probes=probe_curve(directory, row))
            if baseline:
                lengths = read_scores(directory, row, datasets, lengths, metrics, losses)
                run["scores"][arm] = row["val_scores_sha256"]
                run["checkpoints"][arm] = row["checkpoint_sha256"]
                run["curves"][arm] = {"warm": row["probes"]}

        for arm in (("no_tempo",) if baseline else arms):
            if baseline:
                directory = old_root / "p2" / str(seed) / arm
                row = load_row(directory, seed, arm, "warm")
                base.check_shared(directory, common, row, ("split_sha256", "cache_sha256", "od_sha256", "scaler"))
                run["reference"] = {k: row[k] for k in ("schedule_sha256", "init_sha256", "max_frames",
                                                         "train_sha256", "model_sha256")}
            else:
                directory = new / arm
                row = load_row(directory, seed, arm, "joint")
                check_new(directory, row)
                warm = run["warm"][arm if arm in PURE else "S"]
                if row.get("warm_sha256") != warm["checkpoint"]:
                    raise ValueError(f"{directory}: mismatched warm start")
                run["curves"][arm] = dict(warm=warm["probes"], joint=probe_curve(directory, row))
                before, after = warm["probes"][-1], row["probes"][0]
                if "transfer" in row:
                    before = check_transfer(root, row, warm)
                    run.setdefault("transfers", {})[arm] = row["transfer"]
                if (before["step"] != after["step"] or before["views"] != after["views"]
                        or abs(before["loss"] - after["loss"]) > 1e-6):
                    raise ValueError(f"{directory}: mismatched initial probe")
            lengths = read_scores(directory, row, datasets, lengths, metrics, losses)
            run["scores"][arm] = row["val_scores_sha256"]
            run["checkpoints"][arm] = row["checkpoint_sha256"]
    return common, runs, lengths, metrics, losses


def summarize(root, od_table, features, seeds=base.SEEDS, old_root=None, *, hybrids=HYBRIDS):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(base.SEEDS):
        raise ValueError("Expected distinct seeds from 0, 1, 2")
    val = base.validation_set(base.development_rows())
    datasets = dict(dan=target_set(val, .965), validation=val)
    hybrids = tuple(hybrids)
    common, runs, lengths, metrics, losses = read_results(root, seeds, datasets, od_table, old_root, hybrids=hybrids)
    nps, families = base.validation_features(val, lengths, features)
    common["val_features_sha256"] = base.digest(features)
    readouts = {}
    for name, dataset in datasets.items():
        masks = {**base.group_masks(dataset, lengths, nps), **masks_for_od(dataset, od_table)}
        if old_root is None:
            long_high = masks["both_long_high"]
            if not long_high.all():
                masks["other_pairs"] = ~long_high
            # Selected by the earlier OD analysis on the same validation split.
            # Keep the full dataset as primary and hold the fitted betas fixed.
            prior = np.isin(families, [623951, 2131507])
            keep = ~(prior[dataset.ia] | prior[dataset.ib])
            if prior.any() and keep.any():
                masks["without_od_influences"] = keep
                if (keep & long_high).any():
                    masks["both_long_high_without_od_influences"] = keep & long_high
        groups = {key: group_report(dataset, losses[name], mask) for key, mask in masks.items()}
        means = {a: {key: float(np.mean([m[key] for m in rows])) for key in ("nll", "acc_record")}
                 for a, rows in metrics[name].items()}
        delta = differences({a: np.mean(v, axis=0) for a, v in losses[name].items()})
        sensitivity = {k: base.family_sensitivity(dataset, arr, families) for k, arr in delta.items()}
        readouts[name] = dict(coverage=dataset.coverage, by_seed=metrics[name], means=means,
                              groups=groups, leave_one_mapset_out=sensitivity)
    baseline = old_root is not None
    contrasts = readouts["dan"]["groups"]["overall"]["contrasts"]
    primary = ("S-no_tempo",) if baseline else tuple(k for k in ("L-S", "R60-H60") if k in contrasts)
    checks = {}
    if not baseline and set(seeds) == set(base.SEEDS):
        for key in primary:
            row = contrasts[key]
            checks[key] = row["mean"] <= -.002 and sum(v < 0 for v in row["by_seed"]) >= 2
        if "R60-S" in contrasts:
            checks["R60_beats_S"] = contrasts["R60-S"]["mean"] < 0
    return dict(split="val", stage="warm" if baseline else "joint", target=.965, scale=.4,
                seeds=list(seeds), arms=list(metrics["dan"]), common=common, runs=runs,
                omitted_hybrids=[] if baseline else [a for a in HYBRIDS if a not in hybrids],
                training_probe=fixed_probe_summary(runs, baseline, hybrids),
                long_if_frames_gt=base.LONG_FRAMES, high_if_nps_gt=base.NPS_CUT,
                primary_readout="dan/overall", primary_contrasts=list(primary),
                practical_checks=checks, readouts=readouts,
                notes=["S is the 15-channel CNN. The archived no_tempo arm had 14 active channels and no OD.",
                       "Reported differences are first minus second in calibrated record NLL.",
                       "Each seed and arm fits beta separately on Dan and full P4 validation pairs.",
                       "Groups and mapset exclusions hold the corresponding beta and pair weights fixed.",
                       "Pointwise 95% intervals use 2000 paired account resamples after averaging seeds.",
                       "Intervals exclude retraining uncertainty and multiple-comparison corrections.",
                       "Training curves contain uncalibrated fixed-probe losses at cumulative views.",
                       "H and R share the first 100k S comparisons. These are not additional warm runs."])


def main():
    from scripts.cnn_rf_train import ARMS, OUTPUT

    if set(ARMS) != set(PURE + HYBRIDS):
        raise ValueError("Unexpected RF experiment arms")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--baseline-only", action="store_true")
    scope.add_argument("--hybrids", choices=HYBRIDS, nargs="*", default=HYBRIDS,
                       help="Explicit matched subset of hybrid arms. Supply no names for pure CNNs only.")
    parser.add_argument("--old-root", type=Path, default=old.OUTPUT)
    parser.add_argument("--od-table", type=Path, default=old.OD_TABLE)
    parser.add_argument("--val-features", type=Path, default=base.data.RUN_DIR / "val_features.csv")
    parser.add_argument("--seeds", type=int, choices=base.SEEDS, nargs="+", default=list(base.SEEDS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summarize(args.run_dir, args.od_table, args.val_features, args.seeds,
                       old_root=args.old_root if args.baseline_only else None, hybrids=args.hybrids)
    suffix = "" if args.seeds == list(base.SEEDS) else "_seeds_" + "_".join(map(str, args.seeds))
    if report["omitted_hybrids"]:
        suffix += "_pure" + "".join("_" + arm for arm in args.hybrids)
    stem = "baseline_summary" if args.baseline_only else "summary"
    path = args.output or args.run_dir / f"{stem}{suffix}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    base.dump(path, report)
    print(path)
    for name, readout in report["readouts"].items():
        overall = readout["groups"]["overall"]
        print(name, overall["pairs"], "pairs, record NLL", overall["nll"])
        for key, row in overall["contrasts"].items():
            print(key, f"{row['mean']:+.6f}", "CI", *row["ci_95"], "seeds", *row["by_seed"])
    print("Dan practical checks", report["practical_checks"])


if __name__ == "__main__":
    main()
