"""Validate the five seed-1 backbone variants. No test labels or test calibration."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_backbone_train as bb, cnn_sv35_old90_eval as e
from scripts.master_table_fixed180 import player_spearman

old, p4 = bb.old, e.p4
SEED = bb.SEED
ARMS = ("H60", *bb.ARCHS)
DRAWS = 2000


def verify():
    """Replay architecture, initialization and optimizer-stage transitions on CPU."""
    meta = e.read(old.MANIFEST)
    ref = meta["plans"][str(SEED)]
    data = p4.training_plan(SEED, 600000)[:ref["steps"][-1]]
    if (old.train.plan_digest(data) != ref["digest"] or
            e.sha(old.PLAN / f"{SEED}.npz") != ref["sha256"]):
        raise ValueError("Invalid A995 training plans")
    table = p4.chart_table()
    ids = {k: sorted(table.index[table.split == k]) for k in p4.PARTS}
    stats = bb.exp.base.moments.STATS
    base = old.ROOT / "B" / str(SEED) / "warm"
    src = e.read(base / "config.json")["sources"]
    common = dict(protocol=p4.PROTOCOL, seed=SEED, manifest=e.sha(p4.SPLIT_INFO),
                  train_rows=p4.manifest()["coverage"]["train"]["rows_sha256"],
                  schedule=ref["digest"], sources={k: e.sha(p4.ROOT/k) for k in src},
                  events=bb.exp.aug.eq.EVENTS, stats=e.sha(stats), precision="bf16",
                  max_frames=old.job.rf.MAX_FRAMES, power=2, scale=.4, sv=False, od_input="head",
                  random_mirror=True, mirror_prob=.5, jitter=True, phase_ms=20,
                  old90_manifest=e.sha(old.MANIFEST), old90_source=e.sha(old.__file__))
    report, paths = {}, {a: {} for a in ARMS}

    def context(seed):
        if seed != SEED:
            raise ValueError(seed)
        return None, ids, ref, data, e.read(stats), common.copy()

    def check(ctx, folder, model, cfg, draws):
        arm = cfg.get("backbone", "H60")
        e.check(report, folder, (model, cfg, draws))
        paths[arm][cfg["target"]] = folder
        if cfg["parameters"] != sum(p.numel() for p in model.parameters()):
            raise ValueError(folder)

    with patch.object(old, "context", context), patch.object(old, "fit", check):
        old.run(SEED, "base")
        old.run(SEED, "Old90")
        for arm in bb.ARCHS:
            bb.run(arm)
    paths["C"][10] = paths["H60"][10]
    if len(report) != 23 or any(set(row) != {10,30,50,90} for row in paths.values()):
        raise ValueError("Missing stages")
    print("Verified", len(report), "checkpoints", flush=True)
    return report, paths


def evaluate():
    checks, paths = verify()
    result = dict(protocol=p4.PROTOCOL, seed=SEED, split="val", script=e.sha(__file__),
                  draws=DRAWS, checkpoints=checks, modes={})
    reference = e.read(e.OUT / "val_fit.json")["modes"]
    for mode in ("full", "dan"):
        ds = p4.evaluation("val", dan=mode == "dan")
        family = p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        by_stage = result["modes"][mode] = {}
        for stage in (90,50,30,10) if mode == "full" else (90,):
            preds = {a: np.stack(e.audit.predictions(paths[a][stage], ds.ids, "val")) for a in ARMS}
            if stage == 90 and mode == "full":
                preds.update({a+"d": np.stack((d, np.zeros_like(d))) for a,(d,u) in list(preds.items())})
            values, params, _ = e.budget.validate(ds, family, preds)
            fields = {k:v for k,v in values.items() if k.endswith((".sat",".acc"))}
            pairs = [(a+"."+m, b+"."+m) for a,b in [*((a,"H60") for a in bb.ARCHS),
                     ("A2-80","A2-160")] for m in ("sat","acc")]
            if "H60d" in preds:
                pairs.extend((a+"d.sat","H60d.sat") for a in bb.ARCHS)
                pairs.extend((a+".sat",a+"d.sat") for a in ARMS)
            stats = e.ev.paired(ds, family, np.ones(len(ds.y), bool), fields, pairs, DRAWS)
            by_stage[str(stage)] = stats
            stats["parameters"] = params
            print(mode, stage, {a: [round(stats["metrics"][a+"."+m],6) for m in ("sat","acc")]
                                for a in preds}, flush=True)
            if mode == "full":
                stats["spearman"] = {a:float(player_spearman(preds[a][0], ds.rows, ds.pos)[0]) for a in ARMS}
                stats["u_std"] = {a:float(preds[a][1].std()) for a in ARMS}
            if stage == 90:
                for m in ("sat","acc"):
                    np.testing.assert_allclose(stats["metrics"]["H60."+m],
                        reference[mode]["members"][str(SEED)]["means"]["Old90."+m], atol=1e-10, rtol=0)
                if mode == "dan":
                    stats["near"] = e.ev.paired(ds, family, e.target.near_threshold(ds), fields, pairs, DRAWS)
    e.ev.write(bb.ROOT / "validation.json", result)


if __name__ == "__main__":
    evaluate()
