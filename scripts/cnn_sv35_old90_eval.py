"""Frozen A995 launch comparisons, with old validation calibration and paired uncertainty."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_train as run, cnn_sv35_nocap_audit as audit  # noqa: E402
from scripts import cnn_sv35_nocap_old_target as target  # noqa: E402

p4, ev, budget = target.p4, target.ev, target.budget
sha, read = audit.sha, audit.read
OUT = run.ROOT / "evaluation"
ARMS = ("L", "Old90", "F", "P")
COMPARE = [("L", "Old90"), ("F", "Old90"), ("P", "Old90"), ("F", "P"), ("Old90", "Old50"),
           ("L", "O"), ("Old90", "O"), ("F", "O"), ("Old50", "O")]


def folder(name, seed):
    if name == "L" and not seed:
        return run.prior.sample.ROOT / "L/0"
    return run.ROOT / ("V" if name == "Old50" else name) / str(seed)


def verify():
    """Rebuild all prefix and suffix configurations and verify their checkpoints."""
    report = {}
    meta = read(run.MANIFEST)
    charts = p4.chart_table()
    ids = {part: sorted(charts.index[charts.split == part]) for part in p4.PARTS}
    if run.sample.bp.reference()[1] != meta["reference"]:
        raise ValueError("Reference A changed")
    for s in range(3):
        ref = meta["plans"][str(s)]
        cp = audit.context(s)
        cfg = dict(cp[-1], protocol=p4.PROTOCOL, manifest=sha(p4.SPLIT_INFO),
                   train_rows=p4.manifest()["coverage"]["train"]["rows_sha256"],
                   schedule=ref["digest"], old90_manifest=sha(run.MANIFEST), old90_source=sha(run.__file__))
        full = p4.training_plan(s, 600000)[:ref["steps"][-1]]
        if run.train.plan_digest(full) != cfg["schedule"] or sha(run.PLAN / f"{s}.npz") != ref["sha256"]:
            raise ValueError("Changed 500k draws")
        ctx = None, ids, ref, full, cp[-2], cfg
        with patch.object(run.exp, "ROOT", run.ROOT):
            for stage in ("warm", "joint", "extension"):
                arm = "V" if stage == "extension" else "B"
                built = run.joint.build(ctx) if arm == "V" else run.exp.build(ctx, arm, stage)
                check(report, run.exp.folder_for(arm, s, stage), built)
        for arm in ARMS:
            if s == 0 and arm == "L":
                built = run.prior.build((None, ids, *cp[2:]), arm)
                if built[1]["plan"] != meta["suffix"]["0"]["arms"]["Old90"]["digest"]:
                    raise ValueError("Changed L/0 paired draws")
            else:
                built = run.continuation(ctx, arm)
            check(report, folder(arm, s), built)
        print("Verified endpoints", s, flush=True)
    return report


def check(report, path, built):
    model, cfg, _ = built
    if not run.job.check(path, cfg) or cfg != read(path / "config.json"):
        raise ValueError(f"Invalid endpoint {path}")
    info = read(path / "result.json")
    state = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state["model"])
    if (state["config"] != cfg or run.job.rf.old.state_digest(model) != info["state"]
            or model.link.tolist() != info["link"] or model.local.conv1.weight[:, 12:].count_nonzero()
            or (cfg["target"] >= 50 and info["val_exact"] != p4.manifest()["coverage"]["val"]["charts"])):
        raise ValueError(f"Corrupt endpoint {path}")
    report[str(path.relative_to(p4.ROOT))] = dict(seconds=info["seconds"], model=info["files"]["final.pt"],
                                                 state=info["state"], metadata=sha(path / "result.json"))


def load(ds, frames):
    scores, files = ev.load_scores(ds, frames, ["O"])
    for arm in ("Old50", *ARMS):
        members = {}
        for seed in ev.SEEDS:
            path = folder(arm, int(seed))
            info = read(path / "result.json")
            file = path / f"{ds.split}_scores.csv"
            if sha(file) != info["files"][file.name]:
                raise ValueError(file)
            files.setdefault(arm, {})[seed] = dict(model=info["files"]["final.pt"], scores=sha(file))
            members[seed] = np.stack(audit.predictions(path, ds.ids, ds.split))
        members["ensemble"] = np.mean(list(members.values()), axis=0)
        scores[arm] = members
        scores[arm+"d"] = {s: np.stack((d, np.zeros_like(d))) for s, (d, u) in members.items()}
    return scores, files


def compute(ds, frames, family, dan, frozen=None):
    scores, files = load(ds, frames)
    if (frozen is None) != (ds.split == "val"):
        raise ValueError("Calibration on validation only")
    if frozen:
        for arm, seeds in files.items():
            for s in seeds:
                if seeds[s]["model"] != frozen["files"][arm][s]["model"]:
                    raise ValueError("Test weights differ from validation")
    report = dict(files=files, members={}, metrics={})
    masks = {"all": np.ones(len(ds.y), bool)}
    if dan:
        masks["near"] = target.near_threshold(ds)
    pairs = [(a+"."+k, b+"."+k) for a, b in COMPARE for k in ("sat", "acc")]
    pairs.extend((a+".sat", a+"d.sat") for a in scores if a+"d" in scores)
    for agg, seeds in (("single", ev.SEEDS), ("ensemble", ["ensemble"])):
        fields = {}
        for s in seeds:
            if frozen is None:
                values, params, folds = budget.validate(ds, family, {a: z[s] for a, z in scores.items()})
                report["members"][s] = dict(parameters=params, folds=folds)
            else:
                values = {}
                for a, z in scores.items():
                    params = frozen["members"][s]["parameters"][a]
                    row = budget.losses(ev.oriented(ds, z[s]), ds.y, params)
                    values.update({f"{a}.{k}": v for k, v in row.items()})
                report["members"][s] = {}
            report["members"][s]["means"] = {k: float(np.average(v, weights=ds.weight)) for k, v in values.items()}
            for k, v in values.items():
                if k not in fields:
                    fields[k] = v.copy()
                else:
                    fields[k] += v
            del values
        for v in fields.values():
            v /= len(seeds)
        report["metrics"][agg] = {k: ev.paired(ds, family, mask, fields, pairs, budget.ha.study.DRAWS)
                                  for k, mask in masks.items()}
        print(ds.split, dan, agg, {k: round(v, 6) for k, v in report["metrics"][agg]["all"]["metrics"].items()
                                   if k.endswith(".sat")}, flush=True)
        del fields
    return report


def main():
    OUT.mkdir(exist_ok=True)
    audit_rows = verify()
    frames = p4.ChartCache().frames
    families = p4.chart_table().beatmapset_id
    for split in ("val", "test"):
        result = dict(protocol=p4.PROTOCOL, script=sha(__file__), checkpoints=audit_rows, modes={})
        path = OUT / "val_fit.json"
        if split == "test":
            frozen = read(path)
            result["val_fit_sha256"] = sha(path)
            path = OUT / "heldout.json"
        for mode, dan in budget.MODES.items():
            ds = p4.evaluation(split, dan=dan)
            fit = None if split == "val" else frozen["modes"][mode]
            r = compute(ds, frames, families.loc[ds.ids].to_numpy(), dan, fit)
            result["modes"][mode] = r
            old = read(target.OUT / path.name)["modes"][mode]["groups"]["all"]["metrics"]
            for model, key, seed in (("O", "O3", "ensemble"), ("L", "L", "0")):
                for k in budget.METRICS:
                    np.testing.assert_allclose(r["members"][seed]["means"][model+"."+k], old[key+"."+k],
                                               atol=2e-11, rtol=0.)
        ev.write(path, result)


if __name__ == "__main__":
    main()
