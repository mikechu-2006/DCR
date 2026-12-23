"""Paired fixed180 full-chart training. See docs/plans/2026-12-13_cnn_history.md."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from dcr.cnn_history import CNNHistory
from dcr.cnn_history_data import (
    CACHE_DIR, MANIFEST, PLAN_DIGESTS, RUN_DIR, SCHEDULES, SPLIT,
    ChartCache, load_records, sample_plan,
)
from dcr.cnn_history_eval import EvalSet


def groups(ids, frames, max_frames):
    """Minimize padding without dropping or clipping long charts."""
    ordered = sorted(ids, key=frames.get)
    batch = []
    for i in ordered:
        n = ((frames[i] + 19) // 20) * 20
        if batch and (n * (len(batch) + 1) > max_frames or n > 2 * frames[batch[0]]):
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


def forward(model, cache, ids, device, frozen=None, details=False):
    x, hist, p, lengths = cache.batch(ids)
    p, lengths = p.to(device), lengths.to(device)
    if model.history is not None:
        hist = hist.to(device)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        features = None
        if frozen is None:
            x = x.to(device)
        else:
            missing = [j for j, i in enumerate(ids) if i not in frozen]
            if missing:
                with torch.no_grad():
                    h, d = model.local(x[missing].to(device), lengths[missing])
                    h, d = h.cpu(), d.cpu()
                    for k, j in enumerate(missing):
                        count = (cache.frames[ids[j]] + 1) // 2
                        frozen[ids[j]] = (h[k, :count].clone(), d[k, :count].clone())
            hh = frozen[ids[0]][0].new_zeros((len(ids), p.shape[1], 96))
            dd = hh.new_zeros(p.shape, dtype=torch.float32)
            for j, i in enumerate(ids):
                h, d = frozen[i]
                hh[j, : len(h)] = h
                dd[j, : len(d)] = d
            features = (hh.to(device), dd.to(device))
        result = model(
            x, hist, p, lengths, local_features=features, return_details=details
        )
    if not details:
        return result
    scores, out = result
    w = out["w"]
    metrics = torch.stack(
        [
            (p * (w > 0)).sum(1) / p.sum(1),
            w.amax(1),
            w.square().sum(1).reciprocal(),
            (p * (out["s"].abs() > 0.95)).sum(1) / p.sum(1),
            (
                (p * (out["r"] - scores[:, None]).relu().square()).sum(1) / p.sum(1)
                - 0.01
            ).abs(),
        ],
        dim=1,
    )
    return scores, metrics


def train_step(model, optimizer, cache, item, device, max_frames, *, frozen=None):
    """Take ONE optimizer step. Microbatches are groups of complete charts."""
    ids, ia, ib, y, weights = item
    optimizer.zero_grad(set_to_none=True)
    batches = list(groups(ids, cache.frames, max_frames))
    order = {i: j for j, i in enumerate(i for group in batches for i in group)}
    reorder = torch.tensor([order[i] for i in ids], device=device)
    ia, ib, y, weights = [
        torch.as_tensor(v, device=device) for v in (ia, ib, y, weights)
    ]
    # Extremely long batches use exact score-gradient replay. No dropout or batch stats.
    replay = (
        sum(len(g) * max(cache.frames[i] for i in g) for g in batches)
        > max_frames * 1.5
    )
    with torch.set_grad_enabled(not replay):
        parts = [forward(model, cache, g, device, frozen) for g in batches]
    if replay:
        for v in parts:
            v.requires_grad_(True)
    score = torch.cat(parts)[reorder]
    loss = (
        F.binary_cross_entropy_with_logits(score[ib] - score[ia], y, reduction="none")
        * weights
    ).sum()
    loss.backward()
    if replay:
        for g, v in zip(batches, parts):
            forward(model, cache, g, device, frozen).backward(v.grad)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return loss.detach().item(), norm.item()


def save_file(path, writer):
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    writer(tmp)
    tmp.replace(path)


def dump(path, obj):
    save_file(
        path,
        lambda tmp: tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n"),
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_digest(plan):
    h = hashlib.sha256()
    for ids, *fields in plan:
        for v in [np.array(ids, dtype="<i8"), *fields]:
            h.update(len(v).to_bytes(4, "little"))
            h.update(v.tobytes())
    return h.hexdigest()


@torch.no_grad()
def predict(model, cache, dataset, device, max_frames, csv_path):
    model.eval()
    scores, stats = {}, []
    for g in groups(dataset.ids, cache.frames, max_frames):
        d, vals = forward(model, cache, g, device, details=True)
        scores.update(zip(g, d.tolist()))
        stats.append(vals.cpu())
    stats = torch.cat(stats).numpy()
    if not np.isfinite(stats).all():
        raise FloatingPointError("Nonfinite validation diagnostics")
    labels = [
        "active_mass",
        "largest_grad",
        "effective_tokens",
        "saturation",
        "residual",
    ]
    summary = {
        key: np.quantile(x, [0.1, 0.5, 0.9]).tolist() for key, x in zip(labels, stats.T)
    }
    summary["max_root_residual"] = float(stats[:, -1].max())
    if csv_path:

        def write(tmp):
            with tmp.open("w", newline="") as fp:
                out = csv.writer(fp)
                out.writerow(["beatmap_id", "score", "n_frames"])
                out.writerows((i, scores[i], cache.frames[i]) for i in dataset.ids)

        save_file(csv_path, write)
    return scores, summary


def multiplier(step, n):
    warm = max(1, round(0.05 * n))
    if step < warm:
        return (step + 1) / warm
    return 0.55 + 0.45 * math.cos(math.pi * (step + 1 - warm) / max(1, n - warm))


def optimizer_for(model, stage):
    grouped = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lr = 1e-4 if name.startswith("local.") and stage == "joint" else 3e-4
        decay = 0.0 if name.endswith("bias") or ".norm." in name else 0.01
        grouped.setdefault((lr, decay), []).append(p)
    return torch.optim.AdamW(
        [
            dict(params=params, base_lr=lr, lr=lr, weight_decay=wd)
            for (lr, wd), params in grouped.items()
        ]
    )


def train_stage(args, ctx, stage, arm, frozen=None):
    """Resume only a matching run. Always calibrate on validation, never test."""
    cache, plan, seen, device, val, hashes = ctx
    seed = args.seed
    folder = args.run_dir / str(seed) / stage / arm
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "final.pt"
    latest = folder / "latest.pt"
    start = 0 if stage == "warm" else int(np.searchsorted(seen, 100000))
    stop = int(
        np.searchsorted(seen, dict(warm=100000, frozen=150000, joint=300000)[stage])
    )
    model = CNNHistory(arm, seed, args.query_chunk)
    provenance = dict(
        hashes,
        seed=seed,
        arm=arm,
        stage=stage,
        start=start,
        stop=stop,
        max_frames=args.max_frames,
        query_chunk=args.query_chunk,
        precision="bf16" if device.type == "cuda" else "fp32",
    )
    if stage != "warm":
        init_path = args.run_dir / str(seed) / "warm" / "A" / "final.pt"
        init = torch.load(init_path, map_location="cpu", weights_only=True)
        if (
            any(init["config"][k] != v for k, v in hashes.items())
            or init["step"] != start
        ):
            raise ValueError(
                "Warm run uses a different protocol, model, sampler or dataset"
            )
        model.local.load_state_dict(
            {k[6:]: v for k, v in init["model"].items() if k.startswith("local.")}
        )
        provenance["warm_sha256"] = digest(init_path)
    if frozen is not None:
        model.local.requires_grad_(False)
    model.to(device)
    optimizer = optimizer_for(model, stage)
    resume = final if final.exists() else latest
    step = start
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != provenance:
            raise ValueError(f"Refusing incompatible resume from {resume}")
        step = state["step"]
        if resume == final:
            if step != stop or not (folder / "val_scores.csv").is_file():
                raise ValueError("Incomplete final checkpoint")
            print("Already completed", folder, flush=True)
            return
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        del state
    config = folder / "config.json"
    if config.exists() and json.loads(config.read_text()) != provenance:
        raise ValueError(f"Config mismatch: {config}")
    dump(config, provenance)

    def event(name, **kw):
        row = dict(
            event=name,
            seed=seed,
            stage=stage,
            arm=arm,
            time=datetime.now(timezone.utc).isoformat(),
            step=step,
            views=int(seen[step]),
            total_steps=stop,
            total_views=int(seen[stop]),
            **kw,
        )
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (folder / "events.jsonl").open("a") as f:
            f.write(line + "\n")

    def save(name, **kw):
        obj = dict(config=provenance, step=step, model=model.state_dict(), **kw)
        save_file(name, lambda path: torch.save(obj, path))

    event(
        "start",
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        parameters=sum(t.numel() for t in model.parameters()),
        job=os.environ.get("SLURM_JOB_ID"),
    )
    tick = time.perf_counter()
    last = step
    losses = []
    try:
        while step < stop:
            factor = multiplier(step - start, stop - start)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * factor
            model.train()
            loss, norm = train_step(
                model,
                optimizer,
                cache,
                plan[step],
                device,
                args.max_frames,
                frozen=frozen,
            )
            if not (math.isfinite(loss) and math.isfinite(norm)):
                raise FloatingPointError(f"loss={loss}, grad_norm={norm}")
            step += 1
            losses.append(loss)
            validate = seen[step] // 50000 != seen[step - 1] // 50000 or step == stop
            if validate or step == start + 1 or step % 25 == 0:
                event(
                    "train",
                    loss=sum(losses) / len(losses),
                    grad_norm=norm,
                    seconds_per_step=(time.perf_counter() - tick) / (step - last),
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30
                    if device.type == "cuda"
                    else 0,
                )
                last = step
                losses.clear()
                tick = time.perf_counter()
            if validate:
                scores, diag = predict(
                    model,
                    cache,
                    val,
                    device,
                    args.max_frames,
                    folder / "val_scores.csv",
                )
                stats = val.evaluate(scores)
                event("val", **stats, diagnostics=diag)
                save(folder / f"views_{int(seen[step] // 50000) * 50000}.pt", val=stats)
                tick = time.perf_counter()
            if step == stop:
                save(final, val=stats)
            elif validate or step % 100 == 0 or step == start + 1:
                save(latest, optimizer=optimizer.state_dict())
        event("done")
    except Exception as exc:
        event("error", message=str(exc))
        raise


def run(args):
    cache = ChartCache(args.cache_dir)
    records = load_records()
    if set(cache.ids) != set(records.beatmap_id):
        raise ValueError("Cached chart IDs do not match the fixed180 split")
    for src, key in [(SPLIT, "split_sha256"), (MANIFEST, "manifest_sha256")]:
        if digest(src) != cache.index[key]:
            raise ValueError(f"Cache input mismatch: {src}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment expects CUDA BF16")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    seed = args.seed
    plan = sample_plan(records, seed)
    seen = np.cumsum([0] + [len(it[3]) for it in plan])
    warm = int(np.searchsorted(seen, 100000))
    schedule_hash = plan_digest(plan)
    if (((warm, seen[warm]), (len(plan), seen[-1])) != SCHEDULES[seed]
            or schedule_hash != PLAN_DIGESTS[seed]):
        raise ValueError("Sampling differs from the locked CNN P4 schedule")
    hashes = {
        "schedule_sha256": schedule_hash,
        "split_sha256": digest(SPLIT),
        "cache_sha256": digest(args.cache_dir / "index.json"),
    }
    for name in [
        "cnn_history",
        "cnn_history_data",
        "cnn_history_train",
        "cnn_history_eval",
    ]:
        hashes[name] = digest(Path(__file__).with_name(name + ".py"))
    if args.stage == "test":
        # Scoring only, after the entire matrix is locked.
        for s in range(3):
            for arm in "ABCDE":
                if not (args.run_dir / str(s) / "joint" / arm / "final.pt").is_file():
                    raise ValueError("Wait for all 15 final checkpoints before testing")
        test = EvalSet(records, "test")
        for arm in args.arms:
            dest = args.run_dir / str(seed) / "joint" / arm
            checkpoint = torch.load(
                dest / "final.pt", map_location="cpu", weights_only=True
            )
            if any(checkpoint["config"][k] != v for k, v in hashes.items()):
                raise ValueError("Test provenance mismatch")
            model = CNNHistory(arm, seed, args.query_chunk)
            model.load_state_dict(checkpoint["model"])
            predict(
                model.to(device),
                cache,
                test,
                device,
                args.max_frames,
                dest / "test_scores.csv",
            )
        return
    schedule = args.run_dir / str(seed) / "schedule.npz"
    schedule.parent.mkdir(exist_ok=True)
    if not schedule.exists():
        if args.stage in ("frozen", "joint"):
            raise FileNotFoundError(f"Run the shared warm stage first: {schedule}")

        def write_plan(tmp):
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    views=seen,
                    lengths=[len(it[0]) for it in plan],
                    **{
                        key: np.concatenate([it[j] for it in plan])
                        for j, key in enumerate(("ids", "ia", "ib", "y", "weights"))
                    },
                )

        save_file(schedule, write_plan)
    ctx = (cache, plan, seen, device, EvalSet(records, "val"), hashes)
    if args.stage in ("warm", "all"):
        train_stage(args, ctx, "warm", "A")
    if seed == 0 and args.stage in ("frozen", "all"):
        frozen = {}
        for arm in args.arms:
            if arm != "A":
                train_stage(args, ctx, "frozen", arm, frozen=frozen)
        del frozen
    if args.stage in ("joint", "all"):
        for arm in args.arms:
            train_stage(args, ctx, "joint", arm)


@contextmanager
def run_lock(args):
    """Allow independent branches to share the immutable warm checkpoint."""
    branch = args.stage in ("frozen", "joint")
    with ExitStack() as stack:
        def acquire(name, mode):
            file = stack.enter_context((args.run_dir / name).open("a"))
            fcntl.flock(file, mode | fcntl.LOCK_NB)

        acquire(f"seed-{args.seed}.lock", fcntl.LOCK_SH if branch else fcntl.LOCK_EX)
        if branch:
            for arm in sorted(set(args.arms)):
                if args.stage == "frozen" and arm == "A":
                    continue
                acquire(f"seed-{args.seed}-{args.stage}-{arm}.lock", fcntl.LOCK_EX)
        yield


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument(
        "--stage", choices=["warm", "frozen", "joint", "all", "test"], default="all"
    )
    ap.add_argument("--arms", default="ABCDE")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--max-frames", type=int, default=480000)
    ap.add_argument("--query-chunk", type=int, default=512)
    args = ap.parse_args()
    if (
        not args.arms
        or not set(args.arms) <= set("ABCDE")
        or len(set(args.arms)) != len(args.arms)
    ):
        ap.error("Select one or more distinct arms from ABCDE")
    if args.stage == "frozen" and (args.seed != 0 or not set(args.arms) - {"A"}):
        ap.error("The frozen diagnostic is defined for seed 0, arms B–E")
    args.run_dir.mkdir(exist_ok=True, parents=True)
    with run_lock(args):
        run(args)


if __name__ == "__main__":
    main()
