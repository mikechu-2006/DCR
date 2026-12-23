"""H60 crossed experiment. Four binary factors plus fixed-draw order and reproducibility controls."""

import argparse
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_train as job  # noqa: E402

base, rf, train = job.base, job.rf, job.train
ROOT = job.ROOT / "factors"
WARM = tuple("W" + "".join(d) for d in product("01", repeat=2))
CELLS = tuple("".join(d) for d in product("01", repeat=4))
EXTRA = ("copy0", "copy1", "order0", "order1")


def digits(task):
    if task in WARM:
        return tuple(map(int, task[1:]))
    if task in CELLS:
        return tuple(map(int, task))
    if task in EXTRA:
        return (int(task[-1]),) * 4
    raise ValueError(task)


def plan_for(ctx, task):
    keys = digits(task)
    seed = keys[-1]
    if seed != ctx[-1]["seed"]:
        raise ValueError("Wrong schedule")
    (warm, _), (end, _) = base.schedules()[seed]
    plan = ctx[3][:warm] if task in WARM else ctx[3][warm:end]
    if task.startswith("order"):
        ids = np.random.default_rng(20261217 + seed).permutation(len(plan))
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(plan)))
        plan = [plan[i] for i in ids]
    return plan


def setup(ctx, task):
    keys = digits(task)
    plan = plan_for(ctx, task)
    stats = ctx[-2]
    cfg = dict(
        task=task,
        levels=list(keys),
        schedule=ctx[-1]["schedule_sha256"],
        config=ctx[-1],
        script=train.digest(__file__),
        trainer=train.digest(job.__file__),
        sha=train.plan_digest(plan),
        steps=len(plan),
        views=sum(len(p[1]) for p in plan),
    )
    if task in WARM:
        model = base.NoSV("S", keys[0], stats)
        cfg.update(stage="warm", local_init=rf.old.state_digest(model.local))
    else:
        warm = ROOT / ("W" + task_code(keys[:2]))
        row = job.read(warm / "result.json")
        if (
            row["config"]["levels"] != list(keys[:2])
            or train.digest(warm / "final.pt") != row["files"]["final.pt"]
        ):
            raise ValueError("Mismatched warm source")
        source = torch.load(warm / "final.pt", map_location="cpu", weights_only=True)
        if source["config"] != row["config"]:
            raise ValueError("Wrong warm config")
        state = source["model"]
        model = base.NoSV("H60", keys[2], stats)
        local = {
            k.removeprefix("local."): v
            for k, v in state.items()
            if k.startswith("local.")
        }
        model.local.load_state_dict(local)
        with torch.no_grad():
            model.od_slope.copy_(state["od_slope"])
        if (
            model.attention.out.weight.count_nonzero()
            or model.attention.ffn[-1].weight.count_nonzero()
        ):
            raise ValueError("Non-identity insertion")
        cfg.update(
            stage="joint",
            warm=row["files"]["final.pt"],
            attention=rf.old.state_digest(model.attention),
            field=model.field,
        )
    cfg.update(initial=rf.old.state_digest(model))
    return model, cfg, plan


def task_code(keys):
    return "".join(str(x) for x in keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=WARM + CELLS + EXTRA)
    task = parser.parse_args().task
    os.umask(0o077)
    folder = ROOT / task
    with job.lock(folder):
        ctx = base.prepare(digits(task)[-1])
        model, cfg, plan = setup(ctx, task)
        model.to(job.DEVICE)
        opt = train.optimizer_for(model, cfg["stage"])
        job.fit(ctx, model, opt, folder, cfg, plan, include_train=False)


if __name__ == "__main__":
    main()
