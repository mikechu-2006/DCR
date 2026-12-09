#!/usr/bin/env python3
"""Level B: end-to-end fine-tuning of the token MLP with a chosen aggregation.

Warm start: the per-seed mlp_pool head (mean aggregation) from
results/e3_e4/pool_mlp/mlp_pool/s{seed}/head.pt.  The encoder and token cache are
frozen; only the 512->128->GELU->1 MLP g is fine-tuned.

Arms (all on top of the same linear base w_A.zhat):
  mean : judgement-weighted mean of g(v_i)                  (control: same extra
         training budget with the baseline aggregation)
  tp   : dcr/threshold_pool.threshold_pool(g(v_i), p_i, delta)
         delta = kappa * sigma_warm, sigma_warm from the Level A scan
  lp   : (sum_i p_i max(g(v_i),0)^p / sum_i p_i)^(1/p)

Level A picks kappa* and p* on the val record; Level B retrains those two arms and
the mean control with 3 seeds, then compares on test (val-fit beta frozen).

Usage:
  python scripts/fit_agg_ext.py --token-dir results/e3_e4/token_states \
    --emb-dir results/e3_e4/emb/l512/ep08 --matrix-root results/e3_e4/matrix \
    --warm-heads results/e3_e4/pool_mlp --sigma-json results/e3_e4/agg_ext/levelA_scan.json \
    --out-dir results/e3_e4/agg_ext/levelB --arms mean,tp,lp --kappa 0.2 --lp-power 8 \
    --seeds 0,1,2 --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, metrics  # noqa: E402
from fit_pool_mlp_swap import (TokenCache, build_pairs, load_canonical,  # noqa: E402
                               prepare)
from fit_radius_readout_matrix import MLP  # noqa: E402
from dcr.threshold_pool import threshold_pool  # noqa: E402

SPLITS = ("train", "val", "test")
DIM = 512


def log(msg):
    print("[agg-ext-B] " + str(msg), flush=True)


def eval_pairs(x, pr):
    beta, _ = fit_beta(x, pr["ia"], pr["ib"], pr["y"], pr["w"])
    return float(beta), metrics(x, pr["ia"], pr["ib"], pr["y"], pr["w"], pr["pp"], beta)


def chunk_plan(nr, budget):
    order = np.argsort(nr, kind="stable")
    cum = np.cumsum(nr[order])
    chunks, a = [], 0
    while a < len(order):
        base = int(cum[a - 1]) if a > 0 else 0
        b = int(np.searchsorted(cum, base + budget, side="right"))
        b = min(max(b, a + 1), len(order))
        chunks.append(order[a:b])
        a = b
    return chunks


def row_ranges(rs, nr):
    tot = int(nr.sum())
    cuml = np.cumsum(nr)
    seg_off = np.concatenate([[0], cuml[:-1]])
    offsets = np.repeat(rs - seg_off, nr)
    rows = np.arange(tot, dtype=np.int64) + offsets
    cot = np.repeat(np.arange(len(nr)), nr)
    return rows, cot


def gather_chunk(model, cache, split, charts, rows_np):
    sl = cache.slices[split]
    rs = sl["row_start"][charts]
    nr = sl["n_rows"][charts]
    rows, cot = row_ranges(rs, nr)
    rows_t = torch.as_tensor(rows, device=cache.device)
    hv = cache.h.index_select(0, rows_t)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                        enabled=cache.device.type == "cuda"):
        r = model(hv)
    return r, rows_t, cot, nr


def phi_mean(model, cache, split, charts, budget=800_000):
    out = torch.zeros(len(charts), dtype=torch.float32, device=cache.device)
    parts, poss = [], []
    for ch in chunk_plan(cache.slices[split]["n_rows"][charts], budget):
        r, rows_t, cot, nr = gather_chunk(model, cache, split, charts[ch], None)
        r = r.float()
        p = cache.p.index_select(0, rows_t)
        mass = torch.zeros(len(ch), dtype=torch.float32, device=cache.device)
        mass = mass.index_add(0, torch.as_tensor(cot, device=cache.device), p)
        acc = torch.zeros(len(ch), dtype=torch.float32, device=cache.device)
        acc = acc.index_add(0, torch.as_tensor(cot, device=cache.device), p * r)
        parts.append(acc / mass.clamp_min(1e-9))
        poss.append(ch)
    allr = torch.cat(parts)
    out = out.index_copy(0, torch.as_tensor(np.concatenate(poss), device=cache.device), allr)
    return out


def phi_lp(model, cache, split, charts, power, budget=800_000):
    out = torch.zeros(len(charts), dtype=torch.float32, device=cache.device)
    parts, poss = [], []
    for ch in chunk_plan(cache.slices[split]["n_rows"][charts], budget):
        r, rows_t, cot, nr = gather_chunk(model, cache, split, charts[ch], None)
        s = torch.clamp(r.float(), min=0.0)
        cot_t = torch.as_tensor(cot, device=cache.device)
        p = cache.p.index_select(0, rows_t)
        mass = torch.zeros(len(ch), dtype=torch.float32, device=cache.device)
        mass = mass.index_add(0, cot_t, p)
        num = torch.zeros(len(ch), dtype=torch.float32, device=cache.device)
        num = num.index_add(0, cot_t, p * s.pow(power))
        parts.append((num / mass.clamp_min(1e-9)).pow(1.0 / power))
        poss.append(ch)
    allr = torch.cat(parts)
    out = out.index_copy(0, torch.as_tensor(np.concatenate(poss), device=cache.device), allr)
    return out


def phi_tp(model, cache, split, charts, delta, budget=600_000):
    out = torch.zeros(len(charts), dtype=torch.float32, device=cache.device)
    parts, poss = [], []
    for ch in chunk_plan(cache.slices[split]["n_rows"][charts], budget):
        r, rows_t, cot, nr = gather_chunk(model, cache, split, charts[ch], None)
        r = r.float()
        p = cache.p.index_select(0, rows_t)
        C = len(ch)
        K = int(nr.max())
        cot_t = torch.as_tensor(cot, device=cache.device)
        pos = torch.arange(int(cot.size), device=cache.device) - \
            torch.as_tensor(np.concatenate([[0], np.cumsum(nr)[:-1]]), device=cache.device)[cot_t]
        d_pad = torch.zeros(C, K, dtype=torch.float32, device=cache.device)
        p_pad = torch.zeros(C, K, dtype=torch.float32, device=cache.device)
        valid = torch.zeros(C, K, dtype=torch.bool, device=cache.device)
        d_pad[cot_t, pos] = r
        p_pad[cot_t, pos] = p
        valid[cot_t, pos] = True
        x, _, _ = threshold_pool(d_pad, p_pad, valid, delta=float(delta))
        parts.append(x)
        poss.append(ch)
    allr = torch.cat(parts)
    out = out.index_copy(0, torch.as_tensor(np.concatenate(poss), device=cache.device), allr)
    return out


def train_one(arm, args, data, pairs, cache, warm_head, sigma, seed):
    device = cache.device
    torch.manual_seed(int(seed))
    model = MLP(DIM, args.hidden).to(device)
    wstate = torch.load(warm_head, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(wstate)
    tr = pairs["train"]
    ia = torch.as_tensor(tr["ia"].astype(np.int64), device=device)
    ib = torch.as_tensor(tr["ib"].astype(np.int64), device=device)
    yy = torch.as_tensor(tr["y"], dtype=torch.float32, device=device)
    ww = torch.as_tensor(tr["w"], dtype=torch.float32, device=device)
    base = {s: torch.as_tensor(data[s]["base"], device=device) for s in SPLITS}
    delta = float(args.kappa) * float(sigma)

    def phi(charts, split):
        if arm == "mean":
            return phi_mean(model, cache, split, charts)
        if arm == "lp":
            return phi_lp(model, cache, split, charts, float(args.lp_power))
        return phi_tp(model, cache, split, charts, delta)

    def val_scores():
        with torch.no_grad():
            r = phi(np.arange(len(data["val"]["zhat"]), dtype=np.int64), "val")
        return data["val"]["base"] + r.cpu().numpy().astype(np.float64)

    n = len(tr["y"])
    spe = max(1, n // args.batch_pairs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, spe * args.epochs), eta_min=args.lr * 0.05)
    rng = np.random.default_rng(int(seed))
    bv0, mv0 = eval_pairs(val_scores(), pairs["val"])
    log("  %s seed=%d warm-start val=%.6f beta=%.4f (delta=%.5f sigma=%.5f)"
        % (arm, seed, mv0["record"], bv0, delta, sigma))
    best = {"rec": float(mv0["record"]), "ep": -1,
            "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    bad = 0
    curves = [{"epoch": 0, "train_loss": None, "val_record": float(mv0["record"]),
               "val_beta": float(bv0)}]
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(n)
        ep_loss = 0.0
        nstep = 0
        for s in range(spe):
            sel = perm[s * args.batch_pairs:(s + 1) * args.batch_pairs]
            a = ia[sel]
            b = ib[sel]
            uniq, inv = np.unique(np.concatenate([a.cpu().numpy(), b.cpu().numpy()]),
                                  return_inverse=True)
            res = phi(uniq, "train")
            ra = res[torch.as_tensor(inv[:len(a)], device=device)]
            rb = res[torch.as_tensor(inv[len(a):], device=device)]
            logit = (base["train"][b] + rb) - (base["train"][a] + ra)
            loss = (ww[sel] * F.binary_cross_entropy_with_logits(
                logit, yy[sel], reduction="none")).sum() / ww[sel].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            nstep += 1
        model.eval()
        xv = val_scores()
        beta, mv = eval_pairs(xv, pairs["val"])
        rec = float(mv["record"])
        curves.append({"epoch": ep + 1, "train_loss": ep_loss / max(1, nstep),
                       "val_record": rec, "val_beta": beta})
        log("  %s seed=%d ep=%d train=%.5f val=%.6f beta=%.4f (%.0fs)"
            % (arm, seed, ep + 1, ep_loss / max(1, nstep), rec, beta, time.time() - t0))
        if rec < best["rec"] - 1e-6:
            best = {"rec": rec, "ep": ep,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best["state"])
    model.eval()
    out = {"arm": arm, "seed": int(seed), "best_ep": best["ep"] + 1,
           "curves": curves, "scores": {}, "warm_start_val": float(mv0["record"])}
    xs = {}
    for split in ("val", "test"):
        with torch.no_grad():
            r = phi(np.arange(len(data[split]["zhat"]), dtype=np.int64), split)
        xs[split] = data[split]["base"] + r.cpu().numpy().astype(np.float64)
        out["scores"][split] = xs[split]
    bv, mv = eval_pairs(xs["val"], pairs["val"])
    mt = metrics(xs["test"], pairs["test"]["ia"], pairs["test"]["ib"],
                 pairs["test"]["y"], pairs["test"]["w"], pairs["test"]["pp"], bv)
    out["val"] = {"beta": bv, "metrics": mv}
    out["test"] = {"beta": bv, "metrics": mt}
    return model, out


def main():
    ap = argparse.ArgumentParser(description="Level B aggregation fine-tuning")
    ap.add_argument("--token-dir", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--matrix-root", type=Path, required=True)
    ap.add_argument("--unit", default="l512/ep08")
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--warm-heads", type=Path, required=True)
    ap.add_argument("--sigma-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", default="mean,tp,lp")
    ap.add_argument("--kappa", type=float, default=0.2)
    ap.add_argument("--lp-power", type=float, default=8.0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    canonical = load_canonical(Path(args.emb_dir))
    pairs = build_pairs(Path(args.split_table), canonical)
    data = prepare(args, canonical)
    cache = TokenCache(Path(args.token_dir), canonical, device)
    sig = json.loads(Path(args.sigma_json).read_text())["sigma_r"]
    seeds = [int(x) for x in args.seeds.split(",")]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    config = {"schema": "dcr.agg_ext_levelB.v1", "args": vars(args),
              "sigma_r": sig, "kappa": args.kappa, "lp_power": args.lp_power,
              "pairs": {s: pairs[s]["n_pairs"] for s in SPLITS},
              "charts": {s: len(canonical[s]) for s in SPLITS},
              "warm_start": "mlp_pool (mean aggregation) per-seed head, fine-tuned"}
    (outdir / "run_config.json").write_text(json.dumps(config, indent=1, default=str) + chr(10))
    results = {}
    for arm in arms:
        adir = outdir / arm
        per_seed, seed_scores = [], {s: [] for s in SPLITS}
        for seed in seeds:
            sigma = float(sig[str(seed)])
            warm = Path(args.warm_heads) / "mlp_pool" / ("s%02d" % seed) / "head.pt"
            model, res = train_one(arm, args, data, pairs, cache, warm, sigma, seed)
            sdir = adir / ("s%02d" % seed)
            sdir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": seed,
                        "best_ep": res["best_ep"], "delta": args.kappa * sigma,
                        "lp_power": args.lp_power}, sdir / "head.pt")
            (sdir / "curves.json").write_text(json.dumps(res["curves"], indent=1) + chr(10))
            for split in ("val", "test"):
                pd.DataFrame({"beatmap_id": canonical[split],
                              "x": res["scores"][split]}).to_parquet(
                    sdir / ("scores_%s.parquet" % split), index=False)
                seed_scores[split].append(res["scores"][split])
            meta = {"arm": arm, "seed": seed, "best_ep": res["best_ep"],
                    "warm_start_val": res["warm_start_val"],
                    "val": res["val"], "test": res["test"]}
            (sdir / "metrics_seed.json").write_text(json.dumps(meta, indent=1) + chr(10))
            per_seed.append(meta)
            log("%s seed=%d best_ep=%d val=%.6f test=%.6f"
                % (arm, seed, res["best_ep"], res["val"]["metrics"]["record"],
                   res["test"]["metrics"]["record"]))
        ens = {s: np.mean(seed_scores[s], axis=0) for s in SPLITS}
        bv, mv = eval_pairs(ens["val"], pairs["val"])
        mt = metrics(ens["test"], pairs["test"]["ia"], pairs["test"]["ib"],
                     pairs["test"]["y"], pairs["test"]["w"], pairs["test"]["pp"], bv)
        edir = adir / "ensemble"
        edir.mkdir(parents=True, exist_ok=True)
        for split in ("val", "test"):
            pd.DataFrame({"beatmap_id": canonical[split], "x": ens[split]}).to_parquet(
                edir / ("scores_%s.parquet" % split), index=False)
        enmeta = {"arm": arm, "seeds": seeds,
                  "val": {"beta": bv, "metrics": mv},
                  "test": {"beta": bv, "metrics": mt}}
        (edir / "metrics_ensemble.json").write_text(json.dumps(enmeta, indent=1) + chr(10))
        results[arm] = {"seeds": per_seed, "ensemble": enmeta}
        log("%s ENSEMBLE val=%.6f test=%.6f beta=%.4f"
            % (arm, mv["record"], mt["record"], bv))
    (outdir / "results.json").write_text(json.dumps(results, indent=1) + chr(10))
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())