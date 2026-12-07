"""Refit matched readouts for the split and continuous frozen S512-L encoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from eval_full_chart_length import (
    SPLITS, Comparisons, add_input_args, changed_charts, load_inputs, paired_summary,
)
from fit_core_readout import fit_beta
from fit_linear_probe_full_chart import fit_bt, whiten


def train_score(scores, pairs):
    a, b, y, w, _ = pairs.arrays
    beta, loss = fit_beta(scores.astype(np.float64), a, b, y, w)
    return beta, loss


def standardize(features, used):
    mu = features[used].mean(0)
    sd = features[used].std(0)
    return mu, np.where(sd > 1e-9, sd, 1.0)


def token_path(root, split, bid):
    name = f"chart_{bid}.npz"
    within_split = root / split / name
    return within_split if within_split.exists() else root / name


class TokenBank:
    """Keep a compact device-resident cache of judgement-bearing states."""

    def __init__(self, data, charts, ref_dir, continuous_dir, policy, device):
        paths = []
        for split, ids in charts.items():
            affected = set(data[split].index[changed_charts(data[split])])
            for bid in ids:
                directory = continuous_dir if policy == "continuous" and bid in affected else ref_dir
                paths.append(token_path(directory, split, bid))
        counts = []
        for path in paths:
            with np.load(path) as patch:
                counts.append(len(patch["positive_p"]))
        self.offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
        self.states = torch.empty((int(self.offsets[-1]), 512), dtype=torch.float16, device=device)
        self.p = torch.empty(int(self.offsets[-1]), dtype=torch.float32, device=device)
        self.anchor = np.zeros((len(paths), 512), np.float32)
        self.device = device
        for i, path in enumerate(paths):
            with np.load(path) as patch:
                h, p = patch["positive_h"], patch["positive_p"]
            if h.shape != (counts[i], 512) or np.any(p <= 0) or not np.isfinite(h).all():
                raise ValueError(f"invalid token cache {path}")
            rows = slice(self.offsets[i], self.offsets[i + 1])
            self.states[rows] = torch.from_numpy(h)
            self.p[rows] = torch.from_numpy(p)
            if len(p):
                self.anchor[i] = (p @ h.astype(np.float32)) / p.sum()
        self.anchor = torch.as_tensor(whiten(self.anchor), dtype=torch.float32, device=device)
        print(f"{policy}: loaded {len(paths)} chart caches, {len(self.p)} judgement tokens", flush=True)

    def gather(self, charts):
        starts, ends = self.offsets[charts], self.offsets[charts + 1]
        count = ends - starts
        group = np.repeat(np.arange(len(charts), dtype=np.int64), count)
        step = np.repeat(starts - np.r_[0, np.cumsum(count[:-1])], count)
        row = np.arange(len(group), dtype=np.int64) + step
        row = torch.as_tensor(row, device=self.device)
        group = torch.as_tensor(group, device=self.device)
        return self.states[row].float(), self.p[row], group


class Head(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.residual = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 1))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
        elif kind == "global":
            self.residual = nn.Linear(512, 1, bias=False)
            nn.init.zeros_(self.residual.weight)
        else:
            self.token_score = nn.Parameter(torch.zeros(512))

    def forward(self, charts, features, globals_, linear, bank, direction):
        score = linear[charts]
        if self.kind == "mlp":
            return score + self.residual(features[charts]).squeeze(-1)
        if self.kind == "global":
            return score + self.residual(globals_[charts]).squeeze(-1)
        h, p, owner = bank.gather(charts)
        logits = p.log() + F.layer_norm(h, (512,)) @ self.token_score
        hi = logits.new_full((len(charts),), float("-inf"))
        hi.scatter_reduce_(0, owner, logits.detach(), reduce="amax", include_self=True)
        weight = (logits - hi[owner]).exp()
        mass = logits.new_zeros(len(charts)).index_add_(0, owner, weight)
        z = h.new_zeros((len(charts), 512)).index_add_(0, owner, h * weight[:, None])
        z = F.normalize(z / mass.clamp_min(1e-9)[:, None], dim=-1)
        # Keep the exact v2 score at zero weights despite FP16 token caching.
        return score + (z - bank.anchor[charts]) @ direction


def full_scores(head, start, count, features, globals_, base, bank, direction, batch=32):
    with torch.no_grad():
        scores = [head(np.arange(lo, min(lo + batch, start + count)), features, globals_,
                       base, bank, direction).cpu().numpy()
                  for lo in range(start, start + count, batch)]
    return np.concatenate(scores).astype(np.float64)


def train_head(kind, args, pairs, offsets, ns, features, globals_, base, bank, direction):
    torch.manual_seed(args.seed)
    head = Head(kind).to(args.device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-3)
    a, b, y, w, _ = pairs["train"].arrays
    start, n = offsets["val"], ns["val"]
    initial = full_scores(head, start, n, features, globals_, base, bank, direction)
    np.testing.assert_allclose(initial, base[start:start+n].cpu().numpy(), atol=5e-4, rtol=5e-4)
    beta, val_loss = train_score(initial, pairs["val"])
    trace = [{"step": 0, "beta": beta, "val_record": val_loss}]
    best = (val_loss, 0, beta, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    for step in range(1, args.steps + 1):
        sample = np.random.default_rng(args.seed + step).integers(len(a), size=args.batch_pairs)
        charts, inverse = np.unique(np.r_[a[sample], b[sample]], return_inverse=True)
        s = head(charts, features, globals_, base, bank, direction)
        ia, ib = inverse[:len(sample)], inverse[len(sample):]
        target = torch.as_tensor(y[sample], device=args.device)
        weight = torch.as_tensor(w[sample], device=args.device)
        loss = F.binary_cross_entropy_with_logits(s[ib] - s[ia], target, weight, reduction="sum")
        loss = loss / weight.sum()
        if not torch.isfinite(loss):
            raise ValueError(f"nonfinite {kind} update {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            val = full_scores(head, start, n, features, globals_, base, bank, direction)
            beta, val_loss = train_score(val, pairs["val"])
            rec = {"step": step, "beta": beta, "val_record": val_loss}
            trace.append(rec)
            print(kind, rec, flush=True)
            if val_loss < best[0]:
                best = (val_loss, step, beta,
                        {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
    val_loss, step, beta, weights = best
    head.load_state_dict(weights)
    return head, dict(step=step, beta=beta, val_record=val_loss, trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser)
    parser.add_argument("--token-v2", type=Path, required=True)
    parser.add_argument("--token-continuous", type=Path, required=True)
    parser.add_argument("--clean-val-ids", type=Path, required=True)
    parser.add_argument("--policy", choices=("split", "continuous"), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-token", action="store_true")
    mode.add_argument("--token-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--batch-pairs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta, data, table = load_inputs(args)
    clean_val = set(map(int, args.clean_val_ids.read_text().split()))
    ids = {split: data[split][0] for split in SPLITS}
    pairs = {split: Comparisons.build(
        table[split], ids[split], 2_000_000 if split == "train" else 0, args.seed,
        clean_val if split == "val" else None) for split in SPLITS}
    ns = {split: len(ids[split]) for split in SPLITS}
    offsets = {"train": 0, "val": ns["train"], "test": ns["train"] + ns["val"]}
    col, gcol = (1, 3) if args.policy == "split" else (2, 4)
    used = np.isin(ids["train"], table["train"].beatmap_id.unique())
    x = {split: data[split][col] for split in SPLITS}
    mu, sd = standardize(x["train"], used)
    z = {split: (x[split] - mu) / sd for split in SPLITS}
    val_candidates = []
    for lam in (1e-4, 1e-3):
        w, _ = fit_bt(z["train"], *pairs["train"].arrays[:4], lam, maxiter=100)
        beta, fit = train_score(z["val"] @ w, pairs["val"])
        val_candidates.append((fit, lam, beta, w))
    val, lam, beta, w = min(val_candidates, key=lambda x: x[0])
    result = {"policy": args.policy, "seed": args.seed, "clean_val_pairs": len(pairs["val"].arrays[0]),
              "steps": args.steps, "heads": {"linear": {"lambda": lam, "beta": beta, "val_record": val}}}
    ref = z["test"] @ w
    scores = {"linear": ref}
    features = torch.as_tensor(np.concatenate(list(z.values())), device=args.device, dtype=torch.float32)
    base = torch.as_tensor(np.concatenate([z[s] @ w for s in SPLITS]), device=args.device, dtype=torch.float32)
    direction = torch.as_tensor(w / sd, device=args.device, dtype=torch.float32)
    gc = {split: whiten(data[split][gcol]) for split in SPLITS}
    gm, gs = standardize(gc["train"], used)
    globals_ = torch.as_tensor(np.concatenate([(gc[s] - gm) / gs for s in SPLITS]),
                               device=args.device, dtype=torch.float32)
    bank = None
    kinds = [] if args.token_only else ["mlp", "global"]
    if not args.skip_token:
        bank = TokenBank(meta, ids, args.token_v2, args.token_continuous, args.policy, args.device)
        ref_token = torch.as_tensor(np.concatenate(list(x.values())), device=args.device, dtype=torch.float32)
        cos = (ref_token * bank.anchor).sum(dim=1)
        valid = ref_token.norm(dim=1) > 0
        result["token_cache_cosine_min"] = float(cos[valid].min())
        if result["token_cache_cosine_min"] < 0.995:
            raise ValueError(f"token cache diverges from frozen embeddings: min cosine {float(cos[valid].min())}")
        kinds.append("token_weight")
    for kind in kinds:
        head, info = train_head(kind, args, pairs, offsets, ns, features, globals_, base, bank, direction)
        current = full_scores(head, offsets["test"], ns["test"], features, globals_, base, bank, direction)
        scores[kind] = current
        result["heads"][kind] = info
        torch.save(head.state_dict(), args.out / f"{kind}.pt")
    for kind, s in scores.items():
        info = result["heads"][kind]
        info["test"] = paired_summary(pairs["test"], meta["test"], ref, s, beta, info["beta"])
    pd.DataFrame({"beatmap_id": ids["test"], **scores}).to_parquet(args.out / "test_scores.parquet", index=False)
    np.savez(args.out / "linear.npz", weights=w, mu=mu, sd=sd, beta=beta)
    (args.out / "refit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
