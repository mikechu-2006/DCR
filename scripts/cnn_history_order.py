"""Validation-only causal order probes for completed history CNN encodings.

For each query, retain the newest 13 encoded buckets and permute only older
complete 25-bucket blocks anchored at the chart start. Incomplete blocks stay
in place. This changes the age of encoded keys and values, never raw events.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_history_paths import add_paths, parse_paths  # noqa: E402
from dcr.cnn_history import CNNHistory, square_threshold  # noqa: E402
from dcr.cnn_history_data import ChartCache  # noqa: E402
from dcr.cnn_history_eval import _read_scores  # noqa: E402
from dcr.cnn_history_train import digest, dump, groups  # noqa: E402
from scripts.cnn_history_memory_probe import compare, correction, validation  # noqa: E402

RECENT = 13
BLOCK = 25
RNG = 20261213


def block_ranks(ids, steps, device):
    """For each legal block count k, map source block to its new position."""
    n = (steps + BLOCK - 1) // BLOCK
    priority = np.stack([np.random.default_rng([RNG, int(i)]).random(n) for i in ids])
    src = np.arange(n)
    legal = src[None, :] < np.arange(n + 1)[:, None]
    # Protected/padded blocks retain their order and follow every eligible block.
    key = np.where(legal, priority[:, None, :], 1. + src)
    return torch.from_numpy(key.argsort(2).argsort(2)).to(device)


def shuffled_lags(ranks, start, end):
    """Lag minus one, in original key order. Attention row i scores bucket i+1."""
    pos = torch.arange(end, device=ranks.device)
    count = (pos[start:] + 1 - RECENT).clamp_min(0) // BLOCK
    dest = ranks[:, count, :][:, :, pos // BLOCK] * BLOCK + pos % BLOCK
    return pos[start:, None] - dest


def memories(history, u, lengths, ids, chunk):
    """u includes the final, never read, input bucket."""
    batch, buckets, _ = u.shape
    steps = buckets - 1
    names = ("original", "shuffle5", "uniform_mass", "head_sum")
    if not steps:
        return {name: u.new_zeros((batch, 1, 4)) for name in names}
    att = history.attention
    x = u[:, :-1]
    q = att.q(x).view(batch, steps, 4, 16).transpose(1, 2)
    k = att.k(x).view(batch, steps, 4, 16).transpose(1, 2)
    values = history.project(x)
    v = values.transpose(1, 2).unsqueeze(-1)
    pos = torch.arange(steps, device=u.device)
    bias = att.time_bias[:, (2 * (pos + 1).float().log2()).long().clamp_max(31)].T
    ranks = block_ranks(ids, steps, u.device)
    parts = {key: [] for key in ("original", "shuffle5", "head_sum")}
    for start in range(0, steps, chunk):
        end = min(steps, start + chunk)
        logits = (q[:, :, start:end] @ k[:, :, :end].transpose(-1, -2)) * .25
        lag = pos[start:end, None] - pos[None, :end]
        future = lag < 0
        for name in ("original", "shuffle5"):
            times = lag[None] if name == "original" else shuffled_lags(ranks, start, end)
            z = logits + bias[times.clamp_min(0)].permute(0, 3, 1, 2)
            z.masked_fill_(future, -torch.inf)
            w = z.softmax(-1) if history.arm == "D" else z.sigmoid_().mul_(.2)
            parts[name].append((w @ v[:, :, :end]).squeeze(-1).transpose(1, 2))
            if name == "original":
                parts["head_sum"].append(w.sum(-1).transpose(1, 2))
    result = {name: torch.cat(xs, dim=1) for name, xs in parts.items()}
    # Preserve the original total separately for each chart, head and query.
    result["uniform_mass"] = result["head_sum"] * values.cumsum(1) / (pos[None, :, None] + 1)
    valid = (pos + 1) * 20 < lengths[:, None]
    return {key: F.pad(m * valid[:, :, None], (0, 0, 1, 0)) for key, m in result.items()}


def diagnostics(lengths, p, s, sums):
    """Onset-weighted within each chart and then equal weight over charts."""
    n = sums.size(1)
    time = torch.arange(n, device=p.device)
    # Include the zero-memory first bucket when computing onset-weighted means.
    absolute = (p * s.abs()).reshape(len(p), n, 10).sum(-1)
    sat = (p * (s.abs() > .95)).reshape(len(p), n, 10).sum(-1)
    mass = p.reshape(len(p), n, 10).sum(-1)
    bins = {"all": torch.ones_like(mass),
            "duration_le120": (lengths <= 12000)[:, None],
            "duration_gt120": (lengths > 12000)[:, None],
            "elapsed_0_30": time < 150,
            "elapsed_30_60": (time >= 150) & (time < 300),
            "elapsed_60_120": (time >= 300) & (time < 600),
            "elapsed_120_plus": time >= 600}
    for name, mask in bins.items():
        total = (mass * mask).sum(1)
        row = torch.cat([((mass * mask)[:, :, None] * sums).sum(1),
                         (absolute * mask).sum(1, keepdim=True),
                         (sat * mask).sum(1, keepdim=True)], dim=1)
        yield name, (row / total.clamp_min(1)[:, None])[total > 0].cpu().numpy()


@torch.no_grad()
def evaluate(args, arm, cache, val):
    folder = args.run_dir / str(args.seed) / "joint" / arm
    path = folder / "final.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if (cfg["seed"], cfg["stage"], cfg["arm"], cfg["stop"]) != (args.seed, "joint", arm, ckpt["step"]):
        raise ValueError("Wrong checkpoint")
    if cfg["cache_sha256"] != digest(args.cache_dir / "index.json"):
        raise ValueError("Wrong cache")
    ref, frames = _read_scores(folder / "val_scores.csv", val)
    beta = ckpt["val"]["beta"]
    np.testing.assert_allclose(val.evaluate(ref, beta)["nll"], ckpt["val"]["nll"], rtol=1e-6)
    np.testing.assert_array_equal(frames, [cache.frames[i] for i in val.ids])
    model = CNNHistory(arm, args.seed, cfg["query_chunk"]).eval()
    model.load_state_dict(ckpt["model"])
    model.to(args.device)
    scores, stats = {}, {}
    for j, ids in enumerate(groups(val.ids, cache.frames, cfg["max_frames"])):
        x, hist, p, lengths = (v.to(args.device) for v in cache.batch(ids))
        h, d = model.local(x, lengths)
        gate = model.history.gate(h)
        u = model.history.encoder(hist, lengths)
        memory = memories(model.history, u, lengths, ids, args.chunk)
        if j == 0:
            torch.testing.assert_close(memory["original"], model.history.memory(hist, lengths),
                                       atol=1e-5, rtol=1e-4)
        sums = memory.pop("head_sum")
        for key, m in memory.items():
            s = correction(gate, m)
            score, _ = square_threshold(d + s, p)
            scores.setdefault(key, {}).update(zip(ids, score.tolist()))
            if key == "original":
                for name, rows in diagnostics(lengths, p, s, sums):
                    stats.setdefault(name, []).append(rows)
        if j % 20 == 0:
            print(arm, len(scores["original"]), flush=True)
    profile = {}
    for name, xs in stats.items():
        rows = np.concatenate(xs)
        if len(rows):
            y = rows.mean(0, dtype=np.float64)
            profile[name] = dict(charts=len(rows), head_sum=y[:4].tolist(),
                                 abs_s=float(y[4]), sat95=float(y[5]))
    metrics = compare(val, scores, beta, frames)
    return dict(checkpoint_sha256=digest(path), archived=ckpt["val"], metrics=metrics,
                correlation_to_archive=float(np.corrcoef(val.vector(ref), val.vector(scores["original"]))[0, 1]),
                original_profile=profile)


@torch.no_grad()
def self_test():
    """Check against explicit per-prefix reordering, with padding and suffix edits."""
    gen = torch.Generator().manual_seed(117)
    n, ids = 139, [2003, 931]
    lengths = torch.tensor([20*n - 17, 20*101])
    u = torch.randn(2, n, 64, generator=gen, dtype=torch.float64)
    ranks = block_ranks(ids, n - 1, "cpu")
    for arm in "DE":
        history = CNNHistory(arm).history.double()
        att = history.attention
        m = memories(history, u, lengths, ids, 19)
        changed = u.clone()
        changed[:, 88:] = 20
        after = memories(history, changed, lengths, ids, 33)
        for name, x in m.items():
            torch.testing.assert_close(x[:, :89], after[name][:, :89])
            assert not x[1, 101:].any() and not x[:, 0].any()
        assert not torch.allclose(m["original"], m["shuffle5"])
        for i, bid in enumerate(ids):
            x = u[i:i+1, :n-1]
            ref = att(x, history.project(x))
            end = int((lengths[i] + 19) // 20)
            torch.testing.assert_close(ref[:, :end-1], m["original"][i:i+1, 1:end])
            for b in (13, 38, 62, 63, 82, 88, 100, 131, 138):
                count = max(0, b - RECENT) // BLOCK
                priority = np.random.default_rng([RNG, bid]).random(count)
                prefix = np.arange(count * BLOCK).reshape(count, BLOCK)[priority.argsort()].flatten()
                order = np.r_[prefix, np.arange(count * BLOCK, b)]
                lag = shuffled_lags(ranks, b-1, b)[i, 0].numpy()
                np.testing.assert_array_equal(lag[order], np.arange(b)[::-1])
                if b >= end:
                    continue
                alt = x[:, order]
                actual = att(alt, history.project(alt))[0, -1]
                torch.testing.assert_close(actual, m["shuffle5"][i, b])
                q = att.q(x[0, b-1]).reshape(4, 16)
                k = att.k(x[0, :b]).reshape(b, 4, 16)
                bins = (2 * torch.arange(b, 0, -1).float().log2()).long()
                z = .25 * (q * k).sum(-1) + att.time_bias[:, bins].T
                w = z.softmax(0) if arm == "D" else .2 * z.sigmoid()
                torch.testing.assert_close(w.sum(0), m["head_sum"][i, b])
                mean = history.project(x[0, :b]).mean(0)
                torch.testing.assert_close(w.sum(0) * mean, m["uniform_mass"][i, b])
    print("D/E explicit reorder, protected tail, uniform weight, causality and padding checks passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_paths(ap)
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--arms", choices=["D", "E", "DE"], default="DE")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = parse_paths(ap)
    if args.self_test:
        return self_test()
    if args.chunk <= 0:
        ap.error("--chunk must be positive")
    cache, val = ChartCache(args.cache_dir), validation(args.legacy)
    data = dict(seed=args.seed, precision="fp32", split="val", coverage=val.coverage, rng=RNG,
                shuffle5="Reorder complete 25-bucket encoded blocks before the last 13 buckets "
                         "by fixed per-chart priorities. Preserve remainder and raw inputs.",
                uniform_mass="Mean scalar value over all completed buckets times original head sum.",
                weighting="Original head sums, abs(s), and fraction abs(s)>0.95 by onset mass "
                          "within chart and bin, then equal chart weight among eligible charts.",
                contrast="Intervention minus original. Paired intervals fix the archived beta.",
                branches={})
    for arm in args.arms:
        output = data["branches"][arm] = evaluate(args, arm, cache, val)
        print(arm, {k: v["delta_nll_refit"] for k, v in output["metrics"].items()}, flush=True)
    dest = args.output or args.run_dir / "explore" / f"order_{args.seed}_{args.arms}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dump(dest, data)


if __name__ == "__main__":
    main()
