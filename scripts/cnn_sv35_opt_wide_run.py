"""Initialize and verify the matched-cost 128-channel H60 warm start."""

import torch

from scripts import cnn_sv35_opt_width as width, cnn_sv35_seed_train as job


def prepare(ctx, dest, device, *, train):
    seed = ctx[-1]["seed"]
    warm, plan, budget = width.plans(ctx, 128)
    s = width.make("S", seed, ctx[-2], 128)
    model = width.make("H60", seed, ctx[-2], 128)
    if (
        job.rf.old.state_digest(s.local) != job.rf.old.state_digest(model.local)
        or not 0.999 <= budget["ratio"] <= 1.0
    ):
        raise ValueError("Unpaired S initialization or unexpected FLOPs")
    path = dest / "warm"
    cfg = dict(
        seed=seed,
        stage="warm",
        width=128,
        source=ctx[-1],
        budget=budget,
        initial=job.rf.old.state_digest(s),
        steps=len(warm),
        script=job.train.digest(__file__),
        cost_script=job.train.digest(width.cost.__file__),
        model_script=job.train.digest(width.__file__),
        trainer=job.train.digest(job.__file__),
    )
    if train:
        path.mkdir(exist_ok=True, parents=True)
        s.to(device)
        job.fit(
            ctx,
            s,
            job.train.optimizer_for(s, "warm"),
            path,
            cfg,
            warm,
            include_train=False,
        )
    if not job.check(path, cfg):
        raise ValueError("Missing widened S")
    row = job.read(path / "result.json")
    for name in ("final.pt", "latest.pt"):
        cp = torch.load(path / name, map_location="cpu", weights_only=True)
        s.load_state_dict(cp["model"])
        if cp["config"] != cfg or job.rf.old.state_digest(s) != row["state"]:
            raise ValueError("Mismatched warm start")
    if cp["step"] != len(warm) or {
        int(v["step"].item()) for v in cp["optimizer"]["state"].values()
    } != {len(warm)}:
        raise ValueError("Wrong warm step")
    model.local.load_state_dict(s.local.state_dict())
    with torch.no_grad():
        model.od_slope.copy_(s.od_slope)
    model.to(device)
    meta = dict(
        offset=0,
        parent=job.train.digest(path / "final.pt"),
        width=128,
        budget=budget,
        warm_sha=job.train.plan_digest(warm),
        warm_steps=len(warm),
        warm_pairs=budget["warm"]["pairs"],
    )
    return model, job.train.optimizer_for(model, "joint"), plan, meta
