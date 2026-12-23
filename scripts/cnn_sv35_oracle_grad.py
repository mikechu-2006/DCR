"""Paired hard/Soft parameter-gradient noise at fixed M Soft 300k weights.

Use the same independent train batches for every seed. No optimizer updates or
gradient files. Variance means the trace of the unbiased sample covariance of
the full parameter vector across batches, before and after global clipping.
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_oracle_full as full  # noqa: E402

run, job = full.run, full.job
STEPS = 128
PROBE_SEED = 281764
PLAN_SHA = "538b376b7ebe570e4290e34dc9a9ddb4556f057c38849f718060f9d9321bdfda"


def probe_plan(scores, core):
    # Four independent player-periods, up to six records each. There can be at
    # most 60 comparisons per update. Keep whole batches including repeats.
    hard = job.p4.training_plan(PROBE_SEED, STEPS * 60)[:STEPS]
    if len(hard) != STEPS or job.train.plan_digest(hard) != PLAN_SHA:
        raise ValueError("Unexpected probe batches")
    soft = [run.relabel(item, "soft", scores, core) for item in hard]
    return hard, soft


def load_model(ctx, folder, key):
    model, _ = job.base.initialize(ctx, "M", "warm")
    cfg, _ = full.params(ctx, model, folder, key)
    path = folder / "full"
    if not job.check(path, cfg):
        raise ValueError("Missing Soft 300k checkpoint")
    row = job.read(path / "result.json")
    cp = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(cp["model"], strict=True)
    if (
        cp["config"] != cfg
        or cfg["objective"] != "soft"
        or cfg["stage"] != "full"
        or job.rf.old.state_digest(model) != row["state"]
        or row["files"].get("final.pt") != job.train.digest(path / "final.pt")
        or model.local.conv1.weight[:, 12:].count_nonzero()
    ):
        raise ValueError("Incorrect M Soft 300k weights")
    return model, row


class Moments:
    """Welford updates on CPU, retaining only a mean vector and scalar moments."""

    def __init__(self):
        self.mean = None
        self.norms = []
        self.m2 = 0.0

    def add(self, vector):
        v = np.asarray(vector, dtype=np.float64)
        if v.ndim != 1 or not np.isfinite(v).all():
            raise ValueError("Invalid gradient")
        if self.mean is None:
            self.mean = np.zeros_like(v)
        if v.shape != self.mean.shape:
            raise ValueError("Changed parameter layout")
        self.norms.append(float(np.linalg.norm(v)))
        n = len(self.norms)
        delta = v - self.mean
        self.mean += delta / n
        self.m2 += float(delta @ delta) * ((n - 1) / n)

    def stats(self):
        n = len(self.norms)
        if n < 2:
            raise ValueError("Need at least two batches")
        return dict(
            variance=self.m2 / (n - 1),
            mean_norm=float(np.linalg.norm(self.mean)),
            rms=float(np.sqrt(np.mean(np.square(self.norms)))),
            median=float(np.median(self.norms)),
            p90=float(np.quantile(self.norms, 0.90)),
        )


def gradients(model, cache, item, soft_y, device, *, force_replay=False):
    """One forward graph shared by both losses, with the trainer's long-batch replay."""
    ids, ia, ib, hard_y, w = item
    groups = list(job.train.groups(ids, cache.frames, job.rf.MAX_FRAMES))
    order = {i: j for j, i in enumerate(i for group in groups for i in group)}
    index = torch.tensor([order[i] for i in ids], device=device)
    ia, ib, w = (torch.as_tensor(x, device=device) for x in (ia, ib, w))
    replay = force_replay or (
        sum(len(g) * max(cache.frames[i] for i in g) for g in groups)
        > 1.5 * job.rf.MAX_FRAMES
    )
    with torch.set_grad_enabled(not replay):
        parts = [job.train.forward(model, cache, g, device) for g in groups]
    if replay:
        for v in parts:
            v.requires_grad_(True)
    scores = torch.cat(parts)[index]
    logits = scores[ib] - scores[ia]
    params = [p for p in model.parameters() if p.requires_grad]

    def vector():
        return torch.cat([p.grad.detach().flatten() for p in params]).cpu().numpy()

    vectors = {}
    for mode, y in (("hard", hard_y), ("soft", soft_y)):
        model.zero_grad(set_to_none=True)
        if replay:
            for v in parts:
                v.grad = None
        target = torch.as_tensor(y, device=device)
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        (loss * w).sum().backward(retain_graph=mode == "hard")
        if replay:
            for g, v in zip(groups, parts, strict=True):
                job.train.forward(model, cache, g, device).backward(v.grad)
        raw = vector()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        vectors[mode] = (raw, vector(), norm.item())
    model.zero_grad(set_to_none=True)
    return vectors, replay


def measure(model, cache, hard, soft, device):
    stats = {k: (Moments(), Moments()) for k in ("hard", "soft")}
    clipped = dict.fromkeys(stats, 0)
    replayed = []
    retries = []
    for i, (item, other) in enumerate(zip(hard, soft, strict=True)):
        if any(not np.array_equal(item[j], other[j]) for j in (0, 1, 2, 4)):
            raise ValueError("Unpaired batches")
        try:
            vectors, replay = gradients(model, cache, item, other[3], device)
        except torch.cuda.OutOfMemoryError:
            retries.append(i)
        # Retry outside the handler so that the failed graph has been released.
        if retries and retries[-1] == i:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            vectors, replay = gradients(
                model, cache, item, other[3], device, force_replay=True
            )
        if replay:
            replayed.append(i)
        for k, (raw, post, norm) in vectors.items():
            stats[k][0].add(raw)
            stats[k][1].add(post)
            clipped[k] += int(norm > 1.0)
    result = {}
    for k, (before, after) in stats.items():
        result[k] = dict(
            **before.stats(),
            **{"clipped_" + key: v for key, v in after.stats().items()},
            clip_rate=clipped[k] / len(hard),
        )
    result["soft_over_hard"] = {
        key: result["soft"][key] / result["hard"][key] if result["hard"][key] else None
        for key in ("variance", "clipped_variance")
    }
    return dict(stats=result, replay_batches=replayed, oom_retries=retries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=range(3))
    parser.add_argument("--regenerated", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    folder = run.ROOT / str(args.seed) / "soft"
    dest = folder / "grad"
    with job.lock(dest):
        ctx = full.prepare(args.seed, args.regenerated)
        scores, core, key = run.targets()
        model, row = load_model(ctx, folder, key)
        hard, soft = probe_plan(scores, core)
        source = dict(
            seed=args.seed,
            state=row["state"],
            checkpoint=row["files"]["final.pt"],
            teacher=key,
            script=job.train.digest(__file__),
            protocol=row["config"]["protocol"],
            parameters=row["config"]["parameters"],
            max_frames=job.rf.MAX_FRAMES,
            probe_seed=PROBE_SEED,
            batches=len(hard),
            groups=4,
            cap=6,
            pairs=sum(len(item[1]) for item in hard),
            hard_plan=PLAN_SHA,
            soft_plan=job.train.plan_digest(soft),
        )
        path = dest / "result.json"
        if path.exists():
            previous = job.read(path)
            if previous["source"] != source:
                raise ValueError("Incompatible prior gradient result")
            print("Verified", path, previous["stats"], flush=True)
            return
        model.to(job.DEVICE).train()
        torch.cuda.reset_peak_memory_stats()
        result = measure(model, ctx[0], hard, soft, job.DEVICE)
        if job.rf.old.state_digest(model) != row["state"]:
            raise ValueError("Weights changed during diagnostic")
        result.update(
            source=source,
            runtime=job.runtime(),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        job.train.dump(path, result)
        print("Finished", path, result["stats"], flush=True)


if __name__ == "__main__":
    main()
