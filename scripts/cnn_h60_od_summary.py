"""Matched P4 validation of H60 with OD in the input, the readout, or neither."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_h60_od_train as routed, cnn_rf_summary as rf  # noqa: E402
from scripts.cnn_rf_od_interaction import measure  # noqa: E402

base = rf.base
ARMS = ("input", "head", "zero")
PAIRS = (("head", "input"), ("zero", "input"), ("head", "zero"))
OD_INFLUENCES = (623951, 2131507)  # Same exploratory exclusion as cnn_rf_summary.


def differences(values):
    return {f"{a}-{b}": np.subtract(values[a], values[b]) for a, b in PAIRS}


def load_input(root, seed, common):
    """Check the original S and H60 runs, including the original two-device replay."""
    rows, configs, shared = {}, {}, {}
    for stage, arm, folder in (("warm", "S", "S/warm"), ("joint", "H60", "H60")):
        path = root / str(seed) / folder
        row = rows[stage] = rf.load_row(path, seed, arm, stage)
        cfg = configs[stage] = json.loads((path / "config.json").read_text())
        state, _ = routed.rf.load_checkpoint(path, cfg)
        if "od_input" in row or "od_slope" in state:
            raise ValueError(f"{path}: expected original input-OD arm")
        base.check_shared(path, common, row, ("split_sha256", "cache_sha256", "od_sha256", "max_frames",
                                             "train_sha256", "model_sha256", "scaler", "stats_sha256", "sources"))
        base.check_shared(path, shared, row, ("init_sha256", "schedule_sha256"))
        rf.probe_curve(path, row)
    warm, joint = rows["warm"], rows["joint"]
    base.check_shared(path, common, joint, ("attention_sha256",))
    if not joint.get("attn_init_sha256") or joint["warm_sha256"] != warm["checkpoint_sha256"]:
        raise ValueError(f"{path}: unmatched S checkpoint or missing attention initialization")
    rf.check_transfer(root, joint, dict(checkpoint=warm["checkpoint_sha256"], probes=warm["probes"]))
    return configs, rows


def load_route(root, seed, route, configs):
    """Derive both expected configs from the matched input arm and verified S checkpoint."""
    tag = "head" if route == "head" else "control"
    code = base.digest(Path(__file__).with_name(f"cnn_rf_od_{tag}.py"))
    warm_cfg = dict(configs["warm"], od_input=route, parameters=503489 + int(route == "head"))
    warm_cfg[f"{tag}_sha256"] = code
    path = root / routed.ROUTES[route] / str(seed)
    state, warm = routed.rf.load_checkpoint(path, warm_cfg)
    alpha = routed.validate_od(state, route)
    if route == "head" and alpha != warm["od_slope"]:
        raise ValueError(f"{path}: inconsistent S readout")
    before = rf.probe_curve(path, warm)[-1]

    path = root / "h60_od" / str(seed) / route
    first = json.loads((path / "result.json").read_text())["probes"][0]
    if not first.get("score_sha256") or dict(first, loss=before["loss"]) != dict(
            before, score_sha256=first["score_sha256"]):
        raise ValueError(f"{path}: unmatched insertion probe")
    cfg = configs["joint"].copy()
    transfer = cfg.pop("transfer")
    cfg.update(od_input=route, parameters=578273 + int(route == "head"),
               warm_sha256=warm["checkpoint_sha256"], warm_od_slope=alpha, warm_source_probe=before,
               warm_code_sha256=code, warm_loss=first["loss"], warm_score_sha256=first["score_sha256"],
               route_sha256=base.digest(routed.__file__), adapter_sha256=transfer["adapter_sha256"],
               runtime=transfer["runtime"])
    state, joint = routed.rf.load_checkpoint(path, cfg)
    slope = routed.validate_od(state, route)
    rf.probe_curve(path, joint)
    return dict(warm=warm, joint=joint), slope


def training_probe(runs):
    out = {}
    for stage in ("warm", "joint"):
        values = {a: [] for a in ARMS}
        grids = []
        for seed, run in runs.items():
            curves = run["curves"]
            for a in ARMS:
                curve = curves[a][stage]
                grid = [(p["step"], p["views"], p["pairs"], p["charts"]) for p in curve]
                if a == "input":
                    reference = grid
                    grids.append([p[:2] for p in grid])
                if grid != reference or (stage == "warm" and curve[0] != curves["input"][stage][0]):
                    raise ValueError(f"Seed {seed} {stage}: unmatched training probes for {a}")
                values[a].append([p["loss"] for p in curve])
        means = {a: np.mean(v, axis=0) for a, v in values.items()}
        out[stage] = dict(step_views_by_seed=grids, mean_loss={a: v.tolist() for a, v in means.items()},
                          mean_delta={k: v.tolist() for k, v in differences(means).items()})
    return out


def readout(ds, scores, losses, lengths, nps, families, od_table):
    masks = {**base.group_masks(ds, lengths, nps), **rf.masks_for_od(ds, od_table)}
    prior = np.isin(families, OD_INFLUENCES)
    keep = ~(prior[ds.ia] | prior[ds.ib])
    if prior.any() and keep.any():
        masks["without_od_influences"] = keep
        if (keep & masks["both_long_high"]).any():
            masks["both_long_high_without_od_influences"] = keep & masks["both_long_high"]
    delta = differences(losses)
    groups = {}
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"No validation pairs in {name}")
        group = measure(ds, delta, mask)
        group["contrasts"] = {k: group.pop(k) for k in delta}
        group["nll"] = {a: float(np.average(np.mean(v, axis=0)[mask], weights=ds.weight[mask]))
                        for a, v in losses.items()}
        groups[name] = group
    means = {a: {k: float(np.mean([r[k] for r in rows])) for k in ("nll", "acc_record")}
             for a, rows in scores.items()}
    sensitivity = {k: base.family_sensitivity(ds, v.mean(0), families) for k, v in delta.items()}
    return dict(coverage=ds.coverage, means=means, by_seed=scores, groups=groups, leave_one_mapset_out=sensitivity)


def summarize(root, od_table, features, seeds=base.SEEDS):
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(base.SEEDS):
        raise ValueError("Expected distinct seeds from 0, 1, 2")
    val = base.validation_set(base.development_rows())
    sets = dict(dan=rf.target_set(val, .965), validation=val)
    common = dict(split_sha256=base.digest(base.data.SPLIT), od_sha256=base.digest(od_table),
                  route_sha256=base.digest(routed.__file__), val_features_sha256=base.digest(features))
    if common["od_sha256"] != rf.old.OD_DIGEST:
        raise ValueError("Unexpected OD table")
    metrics = {k: {a: [] for a in ARMS} for k in sets}
    losses = {k: {a: [] for a in ARMS} for k in sets}
    runs, slopes, lengths = {}, {}, None
    for seed in seeds:
        configs, original = load_input(root, seed, common)
        run = runs[seed] = dict(curves={}, checkpoints={}, scores={}, warm={}, replay={},
                                attn_init_sha256=original["joint"]["attn_init_sha256"],
                                schedule_sha256=original["joint"]["schedule_sha256"])
        for a in ARMS:
            if a == "input":
                rows, path = original, root / str(seed) / "H60"
            else:
                rows, slope = load_route(root, seed, a, configs)
                path = root / "h60_od" / str(seed) / a
                if a == "head":
                    slopes[seed] = dict(warm=rows["warm"]["od_slope"], joint=slope)
            joint = rows["joint"]
            run["curves"][a] = {k: r["probes"] for k, r in rows.items()}
            run["warm"][a] = rows["warm"]["checkpoint_sha256"]
            run["checkpoints"][a] = joint["checkpoint_sha256"]
            run["scores"][a] = joint["val_scores_sha256"]
            run["replay"][a] = dict(drift=joint["warm_loss"] - rows["warm"]["probes"][-1]["loss"],
                                    score_sha256=joint["probes"][0]["score_sha256"])
            lengths = rf.read_scores(path, dict(joint, arm=a), sets, lengths, metrics, losses)
    probes = training_probe(runs)
    nps, families = base.validation_features(val, lengths, features)
    reports = {k: readout(ds, metrics[k], losses[k], lengths, nps, families, od_table) for k, ds in sets.items()}
    return dict(split="val", stage="joint", model="H60", target=.965, scale=.4, seeds=list(seeds),
                complete=set(seeds) == set(base.SEEDS), arms=list(ARMS), common=common, runs=runs,
                od_slope=slopes, training_probe=probes, readouts=reports, excluded_mapsets=OD_INFLUENCES,
                primary_readout="dan/overall", primary_contrasts=[f"{a}-{b}" for a, b in PAIRS],
                notes=["Each route uses its own 100k S warm start and 200k joint continuation.",
                       "Contrasts are first minus second in NLL. Negative values favor the first arm.",
                       "Beta is fitted per seed, arm and validation readout, then fixed for subgroups and exclusions.",
                       "Pointwise 95% intervals resample accounts 2000 times after averaging paired seed deltas.",
                       "Intervals omit training uncertainty and multiple comparison correction.",
                       "OD slope is the head checkpoint coefficient per training-set OD standard deviation."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=routed.rf.OUTPUT)
    parser.add_argument("--od-table", type=Path, default=rf.old.OD_TABLE)
    parser.add_argument("--val-features", type=Path, default=base.data.RUN_DIR / "val_features.csv")
    parser.add_argument("--seeds", type=int, choices=base.SEEDS, nargs="+", default=list(base.SEEDS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = summarize(args.run_dir, args.od_table, args.val_features, args.seeds)
    suffix = "" if out["complete"] else "_seeds_" + "_".join(map(str, args.seeds))
    path = args.output or args.run_dir / "h60_od" / f"summary{suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    base.dump(path, out)
    print(path, "seeds", args.seeds, "OD slope", out["od_slope"])
    for name, rows in out["readouts"].items():
        overall = rows["groups"]["overall"]
        print(name, overall["pairs"], "pairs, record NLL", overall["nll"])
        for k, v in overall["contrasts"].items():
            print(k, f"{v['mean']:+.6f}", "CI", *v["ci_95"], "seeds", *v["by_seed"])


if __name__ == "__main__":
    main()
