#!/usr/bin/env python3
"""Does swapping pooling and the residual MLP help the frozen B readout?

Current B arm (pool then MLP, exactly the matrix B):
    z      = sum_i p_i h_i / sum_i p_i             (judgement-weighted chart vector)
    zhat   = zscore(L2norm(z))                     (train-split stats)
    s_B(c) = w_A . zhat + f(zhat)                  f: 512->128->GELU->1, last layer zero-init

Swapped arm (MLP then pool, "token difficulty then judgement-weighted mean"):
    v_i    = L2norm(h_i)                           (per-token normalisation)
    s(c)   = w_A . zhat + sum_i p_i g(v_i) / sum_i p_i     g same 512->128->GELU->1

Both arms share the frozen encoder, the linear base, the same train pair sample,
the same parameter initialisation (canonical f state per seed), 3 seeds,
val-fit beta frozen on test, and a player_id_base cluster paired bootstrap.

Usage:
  python scripts/fit_pool_mlp_swap.py --token-dir results/e3_e4/token_states \
     --emb-dir results/e3_e4/emb/l512/ep08 --matrix-root results/e3_e4/matrix \
     --out-dir results/e3_e4/pool_mlp --arms pool_mlp,mlp_pool --seeds 0,1,2 --device cuda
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

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402
from fit_radius_readout_matrix import MLP, whiten  # noqa: E402

SPLITS = ("train", "val", "test")
DIM = 512


def log(msg):
    print("[pool-mlp] " + str(msg), flush=True)


def load_canonical(emb_dir: Path):
    out = {}
    for split in SPLITS:
        z = np.load(emb_dir / ("emb_%s.npz" % split))
        out[split] = z["ids"].astype(np.int64)
    return out


def build_pairs(split_table: Path, canonical: dict, cap: int = 2_000_000):
    df = pd.read_parquet(split_table)
    df["beatmap_id"] = df["beatmap_id"].astype(np.int64)
    out = {}
    for split in SPLITS:
        cmap = {int(b): i for i, b in enumerate(canonical[split])}
        sub = df[df["split"] == split]
        sub = sub[sub["beatmap_id"].isin(cmap)].reset_index(drop=True)
        ia, ib, y, w, pp = pair_arrays(sub, cmap, cap if split == "train" else 0, 0)
        out[split] = {"ia": ia, "ib": ib, "y": y, "w": w, "pp": pp,
                      "n_pairs": int(len(y))}
        log("%s pairs=%d charts=%d" % (split, len(y), len(canonical[split])))
    return out


def prepare(args, canonical):
    unit = Path(args.matrix_root) / args.unit
    stats = np.load(unit / "feature_stats.npz")
    mu, sd = stats["mu"].astype(np.float64), stats["sd"].astype(np.float64)
    w_a = np.load(unit / "A" / "w_A.npy").astype(np.float64)
    emb = Path(args.emb_dir)
    data = {}
    for split in SPLITS:
        z = np.load(emb / ("emb_%s.npz" % split))
        if not np.array_equal(z["ids"].astype(np.int64), canonical[split]):
            raise SystemExit("emb ids changed while preparing " + split)
        zz = (whiten(z["z"].astype(np.float64)) - mu) / sd
        data[split] = {"zhat": zz.astype(np.float32),
                       "base": (zz @ w_a).astype(np.float32)}
    log("prepared zhat/base for %s" % {s: len(canonical[s]) for s in SPLITS})
    return data


class TokenCache:
    """Per-token frozen states (only tokens with judgement mass > 0)."""

    def __init__(self, token_dir, canonical, device):
        token_dir = Path(token_dir)
        charts = pd.read_parquet(token_dir / "charts.parquet")
        charts = charts.sort_values("beatmap_id").reset_index(drop=True)
        self.chart_ids = charts["beatmap_id"].astype(np.int64).to_numpy()
        self.row_start = charts["row_start"].astype(np.int64).to_numpy()
        self.n_rows = charts["n_rows"].astype(np.int64).to_numpy()
        self.mass = charts["mass"].astype(np.float32).to_numpy()
        self.device = device
        n = int(self.n_rows.sum())
        mm = np.memmap(token_dir / "h.bin", dtype=np.float16, mode="r")
        if int(mm.size) != n * DIM:
            raise SystemExit("h.bin size %d != n_rows*dim %d" % (mm.size, n * DIM))
        self.h = torch.empty((n, DIM), dtype=torch.float16, device=device)
        step = 1_000_000
        for a in range(0, n, step):
            b = min(n, a + step)
            block = np.array(mm[a * DIM:b * DIM]).reshape(b - a, DIM)
            self.h[a:b].copy_(torch.from_numpy(block))
        del mm
        idx = pd.read_parquet(token_dir / "index.parquet", columns=["beatmap_id", "p_i", "row"])
        rows = idx["row"].to_numpy(np.int64)
        if not np.array_equal(rows, np.arange(n)):
            raise SystemExit("token index rows are not sequential")
        self.p = torch.as_tensor(idx["p_i"].to_numpy(np.float32), device=device)
        pos = {int(b): i for i, b in enumerate(self.chart_ids)}
        self.slices = {}
        for split in SPLITS:
            ids = canonical[split]
            missing = [int(b) for b in ids if int(b) not in pos]
            if missing:
                raise SystemExit("token cache missing %d charts (first %s)"
                                 % (len(missing), missing[:5]))
            sl = np.asarray([pos[int(b)] for b in ids], np.int64)
            self.slices[split] = {
                "row_start": self.row_start[sl],
                "n_rows": self.n_rows[sl],
                "mass": self.mass[sl],
            }
        log("token cache: rows=%d charts=%d h=%.1f GB device=%s"
            % (n, len(self.chart_ids), self.h.numel() * 2 / 1e9, device))


def token_residual(model, cache, split, chart_idx, budget=1_200_000):
    """sum_i p_i g(v_i) / sum_i p_i per chart, differentiable."""
    ci = np.asarray(chart_idx, np.int64)
    if ci.size == 0:
        return torch.zeros(0, dtype=torch.float32, device=cache.device)
    sl = cache.slices[split]
    rs = sl["row_start"][ci]
    nr = sl["n_rows"][ci]
    mass = sl["mass"][ci]
    order = np.argsort(nr, kind="stable")
    cum = np.cumsum(nr[order])
    chunks, a = [], 0
    while a < len(order):
        base = int(cum[a - 1]) if a > 0 else 0
        b = int(np.searchsorted(cum, base + budget, side="right"))
        b = min(max(b, a + 1), len(order))
        chunks.append(order[a:b])
        a = b
    parts, poss = [], []
    for ch in chunks:
        starts = rs[ch]
        lens = nr[ch]
        tot = int(lens.sum())
        cuml = np.cumsum(lens)
        seg_off = np.concatenate([[0], cuml[:-1]])
        offsets = np.repeat(starts - seg_off, lens)
        rows_np = np.arange(tot, dtype=np.int64) + offsets
        cot_np = np.repeat(np.arange(len(ch)), lens)
        rows_t = torch.as_tensor(rows_np, device=cache.device)
        hv = cache.h.index_select(0, rows_t)
        if cache.device.type != "cuda":
            hv = hv.float()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=cache.device.type == "cuda"):
            r = model(hv)
        r = r.float()
        p = cache.p.index_select(0, rows_t)
        cot = torch.as_tensor(cot_np, device=cache.device)
        acc = torch.zeros(len(ch), dtype=torch.float32, device=cache.device)
        acc = acc.index_add(0, cot, p * r)
        m = torch.as_tensor(mass[ch], dtype=torch.float32, device=cache.device)
        parts.append(acc / m.clamp_min(1e-9))
        poss.append(ch)
    allr = torch.cat(parts)
    out = torch.zeros(len(ci), dtype=torch.float32, device=cache.device)
    pos_t = torch.as_tensor(np.concatenate(poss), device=cache.device)
    return out.index_copy(0, pos_t, allr)


def residual(model, arm, data, cache, split, chart_idx=None):
    if chart_idx is None:
        chart_idx = np.arange(len(data[split]["zhat"]), dtype=np.int64)
    if arm == "pool_mlp":
        z = torch.as_tensor(data[split]["zhat"], device=cache.device)
        return model(z.index_select(0, torch.as_tensor(chart_idx, device=cache.device)))
    return token_residual(model, cache, split, chart_idx)


def eval_pairs(x, pr):
    beta, _ = fit_beta(x, pr["ia"], pr["ib"], pr["y"], pr["w"])
    return float(beta), metrics(x, pr["ia"], pr["ib"], pr["y"], pr["w"], pr["pp"], beta)


def ensure_canonical_state(states, seed):
    """Rebuild a missing canonical f state exactly as build_canonical_states does."""
    seed = int(seed)
    if seed in states:
        return
    torch.manual_seed(seed)
    m = MLP(DIM, 128)
    states[seed] = {"f": {k: v.detach().clone() for k, v in m.state_dict().items()}}


def make_model(args, states, seed, device):
    init_seed = (int(args.fixed_init_seed)
                 if getattr(args, "fixed_init_seed", None) is not None else int(seed))
    ensure_canonical_state(states, init_seed)
    model = MLP(DIM, args.hidden).to(device)
    model.load_state_dict({k: v.clone() for k, v in states[init_seed]["f"].items()})
    return model


def train_one(arm, args, data, pairs, states, seed, cache):
    device = cache.device
    model = make_model(args, states, seed, device)
    tr = pairs["train"]
    ia = torch.as_tensor(tr["ia"].astype(np.int64), device=device)
    ib = torch.as_tensor(tr["ib"].astype(np.int64), device=device)
    yy = torch.as_tensor(tr["y"], dtype=torch.float32, device=device)
    ww = torch.as_tensor(tr["w"], dtype=torch.float32, device=device)
    base = {s: torch.as_tensor(data[s]["base"], device=device) for s in SPLITS}
    n = len(tr["y"])
    spe = max(1, n // args.batch_pairs)
    if args.max_steps:
        spe = min(spe, args.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, spe * args.epochs), eta_min=args.lr * 0.05)
    pair_seed = (int(args.fixed_pair_seed)
                 if getattr(args, "fixed_pair_seed", None) is not None else int(seed))
    rng = np.random.default_rng(pair_seed)
    best = {"rec": float("inf"), "ep": -1, "state": None}
    bad = 0
    curves = []
    t0 = time.time()

    def chart_residual(chart_idx, split="train"):
        return residual(model, arm, data, cache, split, chart_idx)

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
            res = chart_residual(uniq)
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
        with torch.no_grad():
            rv = residual(model, arm, data, cache, "val")
        xv = data["val"]["base"] + rv.cpu().numpy().astype(np.float64)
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
    if best["state"] is None:
        raise SystemExit("no early-stop state for %s seed=%d" % (arm, seed))
    model.load_state_dict(best["state"])
    model.eval()
    out = {"arm": arm, "seed": int(seed), "best_ep": best["ep"] + 1, "curves": curves,
           "init_seed": (int(args.fixed_init_seed) if getattr(args, "fixed_init_seed", None) is not None else int(seed)),
           "pair_seed": pair_seed, "scores": {}}
    xs = {}
    for split in ("val", "test"):
        with torch.no_grad():
            r = residual(model, arm, data, cache, split)
        xs[split] = data[split]["base"] + r.cpu().numpy().astype(np.float64)
        out["scores"][split] = xs[split]
    # protocol: beta is fitted on val and frozen on test
    bv, mv = eval_pairs(xs["val"], pairs["val"])
    mt = metrics(xs["test"], pairs["test"]["ia"], pairs["test"]["ib"],
                 pairs["test"]["y"], pairs["test"]["w"], pairs["test"]["pp"], bv)
    out["val"] = {"beta": bv, "metrics": mv}
    out["test"] = {"beta": bv, "metrics": mt}
    return model, out


def load_matrix_scores(unit: Path, split: str):
    p = unit / "B" / "ensemble" / ("scores_%s.parquet" % split)
    d = pd.read_parquet(p)
    return d.set_index("beatmap_id")["x"]


def main():
    ap = argparse.ArgumentParser(description="pool->MLP vs MLP->pool on frozen B")
    ap.add_argument("--token-dir", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--matrix-root", type=Path, required=True)
    ap.add_argument("--unit", default="l512/ep08")
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", default="pool_mlp,mlp_pool")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fixed-init-seed", type=int, default=None,
                    help="use this canonical init for every head (variance decomposition)")
    ap.add_argument("--fixed-pair-seed", type=int, default=None,
                    help="use this pair-shuffle seed for every head (variance decomposition)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--token-budget", type=int, default=1_200_000)
    ap.add_argument("--max-steps", type=int, default=0)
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
    states_payload = torch.load(Path(args.matrix_root) / "init_states.pt",
                                map_location="cpu", weights_only=False)
    states = states_payload["states"]
    cache = TokenCache(Path(args.token_dir), canonical, device)
    seeds = [int(x) for x in args.seeds.split(",")]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    config = {"schema": "dcr.pool_mlp_swap.v1", "args": vars(args),
              "init_sha256": states_payload.get("init_hash"),
              "pairs": {s: pairs[s]["n_pairs"] for s in SPLITS},
              "charts": {s: len(canonical[s]) for s in SPLITS},
              "token_rows": int(cache.h.shape[0])}
    (outdir / "run_config.json").write_text(json.dumps(config, indent=1, default=str) + chr(10))
    results = {}
    for arm in arms:
        adir = outdir / arm
        per_seed, seed_scores = [], {s: [] for s in SPLITS}
        for seed in seeds:
            model, res = train_one(arm, args, data, pairs, states, seed, cache)
            sdir = adir / ("s%02d" % seed)
            sdir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": seed,
                        "best_ep": res["best_ep"]}, sdir / "head.pt")
            (sdir / "curves.json").write_text(json.dumps(res["curves"], indent=1) + chr(10))
            for split in ("val", "test"):
                pd.DataFrame({"beatmap_id": canonical[split],
                              "x": res["scores"][split]}).to_parquet(
                    sdir / ("scores_%s.parquet" % split), index=False)
                seed_scores[split].append(res["scores"][split])
            meta = {"arm": arm, "seed": seed, "best_ep": res["best_ep"],
                    "val": res["val"], "test": res["test"]}
            (sdir / "metrics_seed.json").write_text(json.dumps(meta, indent=1) + chr(10))
            per_seed.append(meta)
            log("%s seed=%d best_ep=%d test_record=%.6f"
                % (arm, seed, res["best_ep"], res["test"]["metrics"]["record"]))
        ens = {s: np.mean(seed_scores[s], axis=0) for s in SPLITS}
        bv, mv = eval_pairs(ens["val"], pairs["val"])
        mt = metrics(ens["test"], pairs["test"]["ia"], pairs["test"]["ib"],
                     pairs["test"]["y"], pairs["test"]["w"], pairs["test"]["pp"], bv)
        erep = {"val": (bv, mv), "test": (bv, mt)}
        edir = adir / "ensemble"
        edir.mkdir(parents=True, exist_ok=True)
        for split in ("val", "test"):
            pd.DataFrame({"beatmap_id": canonical[split], "x": ens[split]}).to_parquet(
                edir / ("scores_%s.parquet" % split), index=False)
        enmeta = {"arm": arm, "seeds": seeds,
                  "val": {"beta": erep["val"][0], "metrics": erep["val"][1]},
                  "test": {"beta": erep["test"][0], "metrics": erep["test"][1]}}
        (edir / "metrics_ensemble.json").write_text(json.dumps(enmeta, indent=1) + chr(10))
        results[arm] = {"seeds": per_seed, "ensemble": enmeta}
        log("%s ENSEMBLE test_record=%.6f beta=%.4f"
            % (arm, enmeta["test"]["metrics"]["record"], enmeta["test"]["beta"]))
    (outdir / "results.json").write_text(json.dumps(results, indent=1) + chr(10))
    unit = Path(args.matrix_root) / args.unit
    if "pool_mlp" in results:
        ref_v = load_matrix_scores(unit, "val").reindex(canonical["val"]).to_numpy(np.float64)
        ref_t = load_matrix_scores(unit, "test").reindex(canonical["test"]).to_numpy(np.float64)
        beta, _ = fit_beta(ref_v, pairs["val"]["ia"], pairs["val"]["ib"],
                           pairs["val"]["y"], pairs["val"]["w"])
        u = float(beta) * (ref_t[pairs["test"]["ib"]] - ref_t[pairs["test"]["ia"]])
        loss = np.logaddexp(0.0, u) - pairs["test"]["y"].astype(np.float64) * u
        b_rec = float((pairs["test"]["w"] * loss).sum() / pairs["test"]["w"].sum())
        arm_rec = results["pool_mlp"]["ensemble"]["test"]["metrics"]["record"]
        check = {"matrix_B_test": float(b_rec), "pool_mlp_arm_test": float(arm_rec),
                 "delta": float(arm_rec - b_rec)}
        (outdir / "replay_check.json").write_text(json.dumps(check, indent=1) + chr(10))
        log("B replay: matrix %.6f pool_mlp arm %.6f delta %+.6f"
            % (check["matrix_B_test"], check["pool_mlp_arm_test"], check["delta"]))
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())