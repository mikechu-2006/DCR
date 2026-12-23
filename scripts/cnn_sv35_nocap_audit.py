"""Verify paired initial states and endpoints on CPU, then score unaugmented train/val."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4_nocap as data  # noqa: E402
from scripts import cnn_sv35_nocap_train as exp, cnn_sv35_nocap_eval as ev  # noqa: E402
from scripts import cnn_sv35_nocap_joint_u as joint  # noqa: E402
from scripts.master_table_fixed180 import pairs, weights  # noqa: E402

read, sha = exp.job.read, exp.train.digest


def context(seed):
    """Rebuild each seed's draws from the local training records, independently of the GPU copy."""
    meta = read(exp.schedule.PLAN / "plans.json")
    ref = meta["plans"][str(seed)]
    plan = data.training_plan(seed, 600000)[:ref["steps"][-1]]
    path = exp.schedule.PLAN / f"{seed}.npz"
    config = read(exp.folder_for("A", seed, "warm") / "config.json")
    sources = {k: sha(data.ROOT / k) for k in config["sources"]}
    stats = exp.base.moments.STATS
    cfg = dict(protocol=data.PROTOCOL, seed=seed, manifest=sha(data.SPLIT_INFO),
               train_rows=data.manifest()["coverage"]["train"]["rows_sha256"],
               schedule=exp.train.plan_digest(plan), sources=sources, events=exp.aug.eq.EVENTS,
               stats=sha(stats), precision="bf16", max_frames=exp.job.rf.MAX_FRAMES,
               power=2, scale=.4, sv=False, od_input="head", random_mirror=True, mirror_prob=.5,
               jitter=True, phase_ms=20)
    if (sha(path) != ref["sha256"] or exp.train.plan_digest(exp.schedule.unpack(path)) != cfg["schedule"]
            or ref["digest"] != cfg["schedule"] or not sources
            or [sum(len(item[3]) for item in plan[:i]) for i in ref["steps"]] != ref["views"]):
        raise ValueError("Stale or unpaired samples")
    return None, None, ref, plan, read(stats), cfg


def predictions(folder, ids, part):
    frame = pd.read_csv(folder / f"{part}_scores.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True)
    np.testing.assert_array_equal(sorted(frame.index), ids)
    d, u = frame.loc[ids, ["score", "u"]].to_numpy().T
    if not np.isfinite([d, u]).all() or np.abs(u).max() > .700001:
        raise ValueError(f"Invalid scores in {folder}")
    return d, u


def metrics(arm, d, u, link, ia, ib, y, w):
    diff = ev.ha.du.pair_logits(d, u, ia, ib)
    z = ev.native_logits(arm, diff, link)
    return dict(nll=float(np.average(np.logaddexp(0, z)-y*z, weights=w)),
                acc=float(np.average((1+np.sign(diff))/2 == y, weights=w)))


def verify(ctx, arm, stage, val):
    model, cfg, _ = joint.build(ctx) if arm == "V" else exp.build(ctx, arm, stage)
    folder = exp.folder_for(arm, cfg["seed"], stage)
    if not exp.job.check(folder, cfg) or read(folder / "config.json") != cfg:
        raise ValueError(f"Incomplete or different config at {folder}")
    row = read(folder / "result.json")
    ck = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    if (ck["config"] != cfg or exp.job.rf.old.state_digest(model) != row["state"]
            or model.local.conv1.weight[:, 12:].count_nonzero()
            or (model.link.tolist() if hasattr(model, "link") else []) != row["link"]):
        raise ValueError(f"Endpoint failed verification at {folder}")
    d, u = predictions(folder, val.ids, "val")
    stats = metrics(arm, d, u, row["link"], val.ia, val.ib, val.y, val.weight)
    return dict(config=sha(folder / "config.json"), state=row["state"], link=row["link"], val=stats,
                d_std=float(d.std()), d_range=float(np.ptp(d)), u_std=float(u.std()))


def train_metrics(results):
    """All train comparisons, chunked by player period. No validation fit or penalty."""
    rows = data.load_records("train")
    ids = sorted(rows.beatmap_id.unique())
    pos = {k: j for j, k in enumerate(ids)}
    values = {}
    for arm, seeds in results.items():
        for seed, stages in seeds.items():
            row = stages["extension"]
            d, u = predictions(exp.folder_for(arm, seed, "extension"), ids, "train")
            row.update(train=dict(nll=0., acc=0.), train_d_std=float(d.std()),
                       train_d_range=float(np.ptp(d)), train_u_std=float(u.std()))
            values[arm, seed] = d, u, row
    count = total = 0
    for _, part in rows.groupby(pd.factorize(rows.player_id)[0] // 1500):
        t = pairs(part, pos)
        w = weights("record", t["pn"], t["n_players"])
        count += len(w)
        total += w.sum()
        for (arm, _), (d, u, row) in values.items():
            stats = metrics(arm, d, u, row["link"], t["ia"], t["ib"], t["y"], w)
            for k, v in stats.items():
                row["train"][k] += float(w.sum()) * v
    if count != data.manifest()["coverage"]["train"]["pairs"]:
        raise ValueError("Incomplete train comparisons")
    for _, _, row in values.values():
        row["train"] = {k: float(v/total) for k, v in row["train"].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=exp.STAGES, default="extension")
    parser.add_argument("--arms", nargs="+", choices=ev.ARMS[1:])
    args = parser.parse_args()
    stages = exp.STAGES[:exp.STAGES.index(args.through)+1]
    arms = args.arms or [a for a in ev.ARMS[1:] if a not in ("U", "V") or "extension" in stages]
    for arm, parent in (("U", "A"), ("V", "B")):
        if arm in arms and (parent not in arms or "extension" not in stages):
            parser.error(f"{arm} requires {parent} and the extension stage")
    val = data.evaluation("val")
    results = {a: {} for a in arms}
    for seed in range(3):
        ctx = context(seed)
        for arm in arms:
            results[arm][seed] = {stage: verify(ctx, arm, stage, val) for stage in stages
                                  if arm not in ("U", "V") or stage == "extension"}
        print("Verified", seed, stages, arms, flush=True)
    if "extension" in stages:
        train_metrics(results)
    for a, seeds in results.items():
        points = [steps[args.through] for steps in seeds.values()]
        print(a, {k: np.mean([p[k]["nll"] for p in points]) for k in ("train", "val") if k in points[0]},
              "val d span", round(np.mean([p["d_range"] for p in points]), 2))
    ev.write(exp.ROOT / f"audit_{args.through}_{''.join(arms)}.json", results)


if __name__ == "__main__":
    main()
