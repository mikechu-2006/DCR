"""Old50 with just the training query changed. All standard score CSVs use 0.4."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_rf
from scripts import cnn_sv35_midtrain_train as mid

old, exp, train, job = mid.old, mid.exp, mid.train, mid.job
ROOT = old.p4.RUN_DIR / "threshold50"
ARMS = ("Old50", "Fixed60", "MidB50")


def budgets(ctx, seed):
    folder = ROOT / "plans"
    meta = job.read(folder / f"{seed}.json")
    path = folder / f"{seed}.npy"
    ref, draws, common = ctx[2], ctx[3], ctx[-1]
    if (meta["seed"] != seed or meta["manifest"] != train.digest(old.MANIFEST)
            or meta["mapping"] != mid.plan.MAPPING or meta["plan"] != ref["digest"]
            or meta["replay"] != train.digest(mid.plan.__file__) or meta["sha256"] != train.digest(path)):
        raise ValueError("Mismatched threshold plan")
    for key, value in common.items():
        if meta["stages"]["warm"]["config"][key] != value:
            raise ValueError(f"Old50 input differs at {key}")
    delta = np.load(path, allow_pickle=False)
    ends = np.cumsum([len(row[3]) for row in draws])
    if (delta.dtype != np.float32 or delta.shape != (ends[-1],)
            or not np.all((delta >= .01) & (delta <= 1))):
        raise ValueError("Invalid midpoint queries")
    return meta, {id(row): v for row, v in zip(draws, np.split(delta, ends[:-1]), strict=True)}


def local_features(net, cache, group, device, ix, delta):
    """Use the historical pair-level root without a scale head in S and H60."""
    x, od, p, lengths = cache.batch(group)
    p = p.to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        fixed, aux = net(x.to(device), od, p, lengths.to(device), return_details=True)
    d = mid.roots.performance(aux["r"][ix], p[ix], delta, power=2) + aux["shift"][ix]
    return torch.stack((d, torch.zeros_like(d), fixed[ix]), dim=1)


@contextmanager
def query(arm, stage, targets):
    """Only override optimizer steps. Evaluation and curve checks always anchor at .4."""
    late = stage == "extension"
    module, name = (old.joint, "step") if late else (exp, "link_step")
    original = getattr(module, name)
    if arm == "Fixed60":
        def step(*args, **kwargs):
            with patch.object(cnn_rf, "SCALE", .6):
                return original(*args, **kwargs)
    elif arm == "MidB50":
        def step(*args, variant="B"):
            assert variant == "B"
            return mid.step(*args, budgets=targets, mix=1.)
    else:
        raise ValueError(arm)
    with patch.object(module, name, step):
        if late or arm == "Fixed60":
            yield
        else:
            with patch.object(mid, "features", local_features):
                yield


def validate_config(cfg, ref):
    ignore = {"parent", "parent_state"}
    if cfg["stage"] != "warm":
        ignore.add("initial")
    for k, v in ref.items():
        if k not in ignore and cfg.get(k) != v:
            raise ValueError(f"Different Old50 protocol at {k}")


def run(seed, arm):
    ctx = old.context(seed)
    meta, targets = budgets(ctx, seed)
    base = ROOT / arm
    dest = base / "V" / str(seed)
    if arm == "Old50":
        src = old.ROOT / "V" / str(seed)
        info = meta["stages"]["extension"]
        cfg = info["config"]
        if train.digest(src / "final.pt") != info["model"]:
            raise ValueError("Unexpected baseline model")
        net = exp.base.NoSV("H60", seed, ctx[-2])
        exp.attach(net, "B")
        exp.attach(net, "U")
        dest.mkdir(parents=True, exist_ok=True)
        for filename in ("final.pt", "val_scores.csv", "test_scores.csv"):
            link = dest / filename
            if not link.exists():
                link.symlink_to(src / filename)
            assert link.resolve() == (src / filename).resolve()
    else:
        ctx[-1].update(training_query=arm, train_a=.6 if arm == "Fixed60" else "pair_midpoint",
                       score_csv_a=.4, threshold_source=train.digest(__file__),
                       mid_source=train.digest(mid.__file__), roots_source=train.digest(mid.roots.__file__),
                       plan_meta=train.digest(ROOT / "plans" / f"{seed}.json"))
        with patch.object(exp, "ROOT", base):
            for stage in exp.STAGES:
                net, cfg, draws = (old.joint.build(ctx) if stage == "extension"
                                   else exp.build(ctx, "B", stage))
                validate_config(cfg, meta["stages"][stage]["config"])
                folder = exp.folder_for(cfg["variant"], seed, stage)
                with query(arm, stage, targets):
                    old.fit(ctx, folder, net, cfg, draws)
                net.cpu()
                torch.cuda.empty_cache()
        info = job.read(dest / "result.json")
    with job.lock(dest):
        ck = torch.load(dest / "final.pt", map_location="cpu", weights_only=True)
        assert ck["config"] == cfg
        net.load_state_dict(ck["model"])
        assert job.rf.old.state_digest(net) == info["state"]
        mid.export(ctx, net, dest, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 7*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.seed, args.arm)
