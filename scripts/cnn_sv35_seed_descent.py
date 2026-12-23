"""Finite single-model steps in the full training gradient at the 50w anneal endpoints."""

import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_seed_fullgrad as f, cnn_sv35_seed_lr as lr  # noqa: E402
from scripts.cnn_sv35_seed_host import RegeneratedCache  # noqa: E402

job = lr.job
ROOT = job.ROOT / "descent"
LENGTHS = {"small": 1e-4, "larger": 1e-3}


def measure(ctx, seed, rows, ids, table):
    source = lr.ROOT / str(seed) / "anneal"
    dest = ROOT / str(seed)
    model, opt, _, cfg = lr.prepare(ctx, "anneal", f.DEVICE)
    row = job.read(source / "result.json")
    expected = row["config"]
    if not math.isclose(cfg["average_multiplier"], expected["average_multiplier"]):
        raise ValueError("Wrong annealing rate")
    cfg["average_multiplier"] = expected["average_multiplier"]
    if not job.check(source, cfg):
        raise ValueError("Missing endpoint")
    cp = torch.load(source / "latest.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(cp["model"])
    if (
        cp["step"] != cfg["steps"]
        or cp["config"] != cfg
        or job.rf.old.state_digest(model) != row["state"]
    ):
        raise ValueError("Unmatched endpoint")
    del opt
    model.train()
    print("Start", seed, flush=True)
    gradient, stats = f.full_gradient(model, ctx[0], ids, table)
    params = [p for p in model.parameters() if p.requires_grad]
    original = [p.detach().clone() for p in params]
    if (
        not 0 < stats["grad_norm"] < math.inf
        or stats["charts"] != rows.beatmap_id.nunique()
    ):
        raise ValueError("Unexpected full gradient")
    audit = dict(
        script=job.train.digest(__file__),
        gradient_code=job.train.digest(f.__file__),
        checkpoint=row["files"]["final.pt"],
        seed=seed,
        stats=stats,
        probes={},
    )
    for arm, length in LENGTHS.items():
        with torch.no_grad():
            direction = -gradient * (length / stats["grad_norm"])
            pieces = direction.split([p.numel() for p in params])
            for p, prev, v in zip(params, original, pieces, strict=True):
                p.copy_(prev + v.reshape_as(p).to(p))
            delta = torch.cat(
                [(p - prev).flatten() for p, prev in zip(params, original)]
            ).double()
        files, _ = job.snapshot(ctx, model, dest / arm)
        x = pd.read_csv(dest / arm / "train_scores.csv", float_precision="round_trip")
        score = (
            x.set_index("beatmap_id", verify_integrity=True)
            .loc[ids, "score"]
            .to_numpy()
        )
        nll, _ = f.derivatives(score, table)
        values = dict(
            norm=delta.norm().item(),
            linear=gradient.dot(delta).item(),
            nll=float(nll),
            change=float(nll - stats["nll"]),
        )
        print(seed, arm, values, flush=True)
        audit["probes"][arm] = dict(files=files, **values)
    model.load_state_dict(cp["model"])
    if job.rf.old.state_digest(model) != row["state"]:
        raise ValueError("Restore failed")
    job.train.dump(dest / "measured.json", audit)


def main():
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
    rows = job.p4.load_records("train")
    ids = sorted(rows.beatmap_id.unique().tolist())
    table = f.pairs(rows, {bid: i for i, bid in enumerate(ids)})
    if len(ids) != 10761 or len(table["y"]) != 4920549:
        raise ValueError("Wrong training set")
    with patch.object(f, "FRAMES", job.rf.MAX_FRAMES):
        for seed in range(3):
            with patch.object(job.p4, "ChartCache", RegeneratedCache):
                ctx = job.base.prepare(seed)
            measure(ctx, seed, rows, ids, table)
    print("Done", flush=True)


if __name__ == "__main__":
    main()
