"""Paired seed-1 depth ablations with equal LN endpoint weights from warm-up."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_a2160_depth as depth, cnn_sv35_pool30_train as pool

old, exp, train, job = pool.old, pool.exp, pool.train, pool.job
ROOT = old.p4.RUN_DIR / "depth"
SEED = 1
ARMS = {"D0": (0, True), "D1": (1, False), "D2": (1, True), "D3": (2, True)}


def context():
    with patch.object(exp.aug, "RandomView", partial(pool.PoolView, arm="A")):
        ctx = old.context(SEED)
    cache = ctx[0].cache
    if not isinstance(cache, pool.PoolView) or not cache.both or cache.sigma != 0:
        raise ValueError("Expected equal weights at both LN endpoints without blur")
    return ctx


def metadata(arm):
    extra, parallel = ARMS[arm]
    sources = {Path(m.__file__).name: train.digest(m.__file__) for m in (pool, depth, depth.bb)}
    return dict(depth_arm=arm, extra_per_side=extra, extra_parallel=parallel if extra else None,
                ln_half=True, sigma_ms=0, variant_pool="A", depth_source=train.digest(__file__),
                depth_dependencies=sources, blocks=12+2*extra, h60_field=6001+256*extra)


@torch.inference_mode()
def finish(ctx, net, folder, cfg, started, files, **_):
    # The old test cache holds only onset counts. Use the event-backed view for
    # both train and validation, leaving test scoring for a separate evaluation.
    inputs, ids = ctx[:2]
    net.eval()
    if (inputs.cache.step is not None or not inputs.cache.both or inputs.cache.sigma
            or net.local.conv1.weight[:,12:].count_nonzero()):
        raise ValueError("Wrong evaluation representation")
    checkpoint = folder / "final.pt"
    train.save_file(checkpoint, lambda p: torch.save(dict(model=net.state_dict(), config=cfg), p))
    files["final.pt"] = train.digest(checkpoint)
    for part in ("val","train"):
        values = exp.predictions(net, inputs, ids[part])
        frame = pd.DataFrame(dict(beatmap_id=ids[part],score=values[:,0],u=values[:,1],
                                  n_frames=[inputs.frames[i] for i in ids[part]]))
        dest = folder / f"{part}_scores.csv"
        train.save_file(dest, lambda p: frame.to_csv(p, index=False))
        files[dest.name] = train.digest(dest)
    train.dump(folder / "result.json", dict(config=cfg, runtime=job.runtime(), files=files,
               seconds=time.monotonic()-started, state=job.rf.old.state_digest(net),
               od_slope=net.od_slope.item(), link=net.link.tolist(), val_count=len(ids["val"])))


def run(arm):
    ctx = context()
    ctx[-1].update(metadata(arm))
    root = ROOT / arm
    extra, parallel = ARMS[arm]
    builder = partial(depth.build, extra=extra, parallel=parallel)
    with (patch.object(exp.base, "NoSV", builder), patch.object(exp, "ROOT", root),
          patch.object(old, "ROOT", root)):
        for stage in ("warm", "joint"):
            old.fit(ctx, exp.folder_for("B", SEED, stage), *exp.build(ctx,"B",stage))
        with patch.object(exp, "finish", finish), patch.object(old.prior, "finish", finish):
            old.fit(ctx, exp.folder_for("V", SEED, "extension"), *old.joint.build(ctx))
            old.fit(ctx, root/"Old90"/str(SEED), *old.continuation(ctx, "Old90"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1., 11*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.arm)
