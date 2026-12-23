"""P4 frozen CNN experiment. Share one forward cache among five OD readouts per seed."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_od_local as heads  # noqa: E402
from scripts import cnn_rf_od_head as source, cnn_rf_train as rf  # noqa: E402

ARMS = tuple("ABCDE")
OUTPUT = rf.OUTPUT / "od_local"
train = rf.train


def continuation(plan, seed):
    start, previous = rf.data.SCHEDULES[seed][0]
    if sum(len(row[1]) for row in plan[:start]) != previous:
        raise ValueError("Unexpected source budget")
    views = 0
    for end, row in enumerate(plan[start:], start+1):
        views += len(row[1])
        if views >= 100000:
            return plan[start:end], views
    raise ValueError("Missing continuation")


def load_source(ctx):
    _, cfg = rf.initialize(ctx, "S", "warm")
    seed = cfg["seed"]
    folder = source.OUTPUT / str(seed)
    row = source.check_head(folder, cfg)
    state, _ = rf.load_checkpoint(folder, source.head_config(cfg))
    net = source.ODHead("S", seed)
    net.load_state_dict(state)
    net.requires_grad_(False).eval()
    old = pd.read_csv(folder / "val_scores.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True).score
    return net, row, old


@torch.no_grad()
def encode(net, cache, ids, device):
    """Discard zero-mass tokens only *after* the entire CNN. Keep the original hidden precision."""
    features, od = {}, {}
    for group in train.groups(ids, cache.frames, rf.MAX_FRAMES):
        x, z, p, n = [t.to(device) for t in cache.batch(group)]
        local = torch.cat((x[:, :12], x[:, 17:19], torch.zeros_like(x[:, :1])), 1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h, r = net.local(local, n)
        use = p > 0
        counts = use.sum(1).tolist()
        if min(counts) <= 0:
            raise ValueError("Empty note sequence")
        packed = torch.cat((h[use].float(), r[use].float()[:, None], p[use].float()[:, None]), 1)
        features.update(zip(group, packed.split(counts), strict=True))
        od.update(zip(group, z.unbind(), strict=True))
    return features, od


def batch(encoded, ids):
    features, od = encoded
    t = pad_sequence([features[i] for i in ids], batch_first=True)
    return t[:, :, :96], t[:, :, 96], t[:, :, 97], torch.stack([od[i] for i in ids])


def update(models, optim, encoded, item, step, total):
    ids, ia, ib, y, weight = item
    inputs = batch(encoded, ids)
    ia, ib, y, weight = [torch.as_tensor(v, device=inputs[0].device) for v in (ia, ib, y, weight)]
    for group in optim.param_groups:
        group["lr"] = group["base_lr"] * train.multiplier(step-1, total)
    optim.zero_grad(set_to_none=True)
    score = torch.stack([model(*inputs) for model in models.values()])
    logits = score[:, ib]-score[:, ia]
    loss = (F.binary_cross_entropy_with_logits(logits, y.expand_as(logits), reduction="none") * weight).sum(1)
    loss.sum().backward()
    # Each arm has independent optimizer moments, a separate clipping norm and its own parameters.
    for model in models.values():
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optim.step()
    with torch.no_grad():
        for model in models.values():
            model.alpha.clamp_(min=0)
    return loss.detach()


@torch.no_grad()
def predictions(models, encoded, ids, frames, *, check=False):
    out = {a: {} for a in models}
    for group in train.groups(ids, frames, rf.MAX_FRAMES):
        inputs = batch(encoded, group)
        for arm, model in models.items():
            score, info = model(*inputs, return_details=True)
            s, w, w0 = (info[k] for k in ("s", "w", "w0"))
            # Difference to keeping baseline weights fixed with the SAME learned head.
            z = inputs[-1]
            if arm in ("D", "E"):
                curve = (model.alpha[0]*(z+1).clamp(max=0) + model.alpha[1]*z.clamp(-1, 0)
                         + model.alpha[2]*z.clamp(0, 1) + model.alpha[3]*(z-1).clamp(min=0))
            else:
                curve = model.alpha*z
            fixed = info["d0"] + curve
            if arm in ("B", "C", "E"):
                offset = torch.tanh(F.layer_norm(inputs[0], (96,)) @ model.v)
                fixed = fixed + curve * (w0*offset).sum(1)
            values = torch.stack((score, info["d0"], (s*w).sum(1), (w-w0).abs().sum(1)*.5, score-fixed), 1)
            if (not torch.isfinite(values).all() or values[:, 2].min() < -1e-6 or values[:, 4].min() < -2e-5):
                raise ValueError("Invalid prediction, negative slope or nonconvex reweighting")
            if check:
                torch.testing.assert_close(score, model(*inputs), atol=2e-6, rtol=0.)
            out[arm].update(zip(group, values.tolist(), strict=True))
    return out


def verify_initial(models, encoded, val, frames, previous):
    outputs = predictions(models, encoded, val.ids, frames, check=True)
    scores = np.array([[values[i][0] for i in val.ids] for values in outputs.values()])
    error = float(np.abs(scores-previous.loc[val.ids].to_numpy()).max())
    spread = float(np.ptp(scores, axis=0).max())
    if spread > 2e-6 or error > 2e-5:
        raise ValueError(f"Source replay mismatch: spread={spread}, error={error}")
    return dict(max_replay_error=error, max_arm_spread=spread)


def finish(folder, model, cfg, records, val, dan, frames):
    table = pd.DataFrame([(i, *records[i], frames[i]) for i in val.ids],
                         columns=["beatmap_id", "score", "d0", "slope", "tv", "changed_score", "n_frames"])
    scores = table.set_index("beatmap_id").score.to_dict()
    path, ckpt = folder / "val_scores.csv", folder / "final.pt"
    train.save_file(path, lambda f: table.to_csv(f, index=False))
    train.save_file(ckpt, lambda f: torch.save(dict(model=model.state_dict(), config=cfg), f))
    result = dict(cfg, alpha=float(model.alpha.detach().mean()), slopes=model.alpha.detach().flatten().tolist(),
                  checkpoint_sha256=train.digest(ckpt), val_scores_sha256=train.digest(path),
                  dan=dan.evaluate(scores), validation=val.evaluate(scores),
                  mean_tv=float(table.tv.mean()), mean_reweighting=float(table.changed_score.mean()))
    train.dump(folder / "result.json", result)
    print("Finished", cfg["arm"], result["slopes"], result["dan"], result["validation"], flush=True)


def fit(seed, root, device):
    then = time.monotonic()
    ctx = rf.prepare(seed, device)
    cache, val, dan, full = ctx[:4]
    net, row, previous = load_source(ctx)
    net.to(device)
    plan, views = continuation(full, seed)
    ids = sorted({i for sample in plan for i in sample[0]})
    if set(ids).intersection(val.ids):
        raise ValueError("Chart overlap between training and validation")
    cfg = dict(seed=seed, views=views, steps=len(plan), source_sha256=row["checkpoint_sha256"],
               source_views=row["views"], source_alpha=row["od_slope"], schedule_sha256=train.plan_digest(plan),
               budget=100000, train_sha256=train.digest(__file__), model_sha256=train.digest(heads.__file__),
               objective="bt", power=2, scale=.4, target=.965, train_charts=len(ids),
               lr=3e-4, weight_decay=.01, precision="bf16_frozen_fp32_head", knots=[-1., 0., 1.],
               **{k: row[k] for k in ("scaler", "split_sha256", "cache_sha256", "od_sha256")})
    config = root/"config.json"
    if config.exists() and json.loads(config.read_text()) != cfg:
        raise ValueError("Run configuration changed")
    train.dump(config, cfg)
    if all((root/a/"result.json").exists() for a in ARMS):
        for a in ARMS:
            rf.load_checkpoint(root/a, json.loads((root/a/"config.json").read_text()))
        print("Verified complete", seed, flush=True)
        return
    models = torch.nn.ModuleDict({a: heads.SensitivityHead(a, row["od_slope"]) for a in ARMS}).to(device)
    print("Preflight", seed, len(ids), views, flush=True)
    held = encode(net, cache, val.ids, device)
    checks = verify_initial(models, held, val, cache.frames, previous)
    print("Replay", checks, flush=True)
    training = encode(net, cache, ids, device)
    optim = train.optimizer_for(models, "warm")
    print("Encoded in", round(time.monotonic()-then, 1), "seconds", flush=True)
    losses = []
    for step, item in enumerate(plan, 1):
        losses.append(update(models, optim, training, item, step, len(plan)))
        if step % 200 == 0 or step == len(plan):
            means = torch.stack(losses).mean(0).tolist()
            if not np.isfinite(means).all():
                raise ValueError("Nonfinite training loss")
            print("Step", step, "loss", means, "elapsed", round(time.monotonic()-then, 2), flush=True)
            losses.clear()
    out = predictions(models, held, val.ids, cache.frames)
    for a, model in models.items():
        folder = root/a
        folder.mkdir(exist_ok=True)
        opts = dict(cfg, **checks, arm=a, parameters=sum(p.numel() for p in model.parameters()))
        train.dump(folder/"config.json", opts)
        finish(folder, model, opts, out[a], val, dan, cache.frames)
    print("Done", seed, "seconds", round(time.monotonic()-then, 1),
          "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3), required=True)
    seed = parser.parse_args().seed
    root = OUTPUT / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    with (root/"train.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(seed, root, torch.device("cuda"))


if __name__ == "__main__":
    main()
