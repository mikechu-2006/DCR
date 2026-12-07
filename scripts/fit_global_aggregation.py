#!/usr/bin/env python3
"""E4: can the 32 frozen global tokens beat their mean on top of B?

The question is narrow: C7 showed that the mean of the 32 global tokens plus a
small MLP adds nothing to B; E4 asks whether that mean was hiding separable
signal.  Protocol is the frozen-radius readout matrix recipe:

  score = w_A . z + f(z) + h(pool(G_1..G_32))

with the same train pairs, canonical (f, h) initialisation, 3 readout seeds,
val-fit beta frozen on test, and a player-cluster paired bootstrap in
analyze_e3_e4.py.

Arms (pooling of the 32 tokens):
  mean        h(zg)                    -- reproduces the matrix BD3 control
  meang       h(mean_t G_t)            -- mean of L2-normalised tokens
  softmax     h(sum_t softmax(v.G_t) G_t)
  transformer 1-layer transformer over the 32 tokens, then mean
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402
from fit_radius_readout_matrix import MLP, whiten  # noqa: E402

SPLITS = ("train", "val", "test")


def log(msg):
    print("[e4] " + str(msg), flush=True)


def load_canonical(emb_dir: Path):
    out = {}
    for split in SPLITS:
        z = np.load(emb_dir / ("emb_%s.npz" % split))
        out[split] = z["ids"].astype(np.int64)
    return out


class AggArm(nn.Module):
    def __init__(self, kind: str, dim: int = 512, hidden: int = 128,
                 heads: int = 4, ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.kind = kind
        self.f = MLP(dim, hidden)
        self.h = MLP(dim, hidden)
        self.att = None
        self.tf = None
        if kind == "softmax":
            self.att = nn.Linear(dim, 1)
            nn.init.zeros_(self.att.weight)
            nn.init.zeros_(self.att.bias)
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(dim, heads, ff, dropout,
                                               batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 1)
            self.tf_ln = nn.LayerNorm(dim)

    def pool(self, g):
        if self.kind == "softmax":
            a = torch.softmax(self.att(g).squeeze(-1), dim=-1)
            return (a.unsqueeze(-1) * g).sum(dim=1)
        if self.kind == "transformer":
            x = self.tf_ln(self.tf(g))
            return x.mean(dim=1)
        if g.dim() == 3:
            return g.mean(dim=1)
        return g

    def forward(self, z, g):
        return self.f(z) + self.h(self.pool(g))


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


def eval_pairs(x, pr):
    beta, _ = fit_beta(x, pr["ia"], pr["ib"], pr["y"], pr["w"])
    return float(beta), metrics(x, pr["ia"], pr["ib"], pr["y"], pr["w"], pr["pp"], beta)


def prepare(args):
    emb = Path(args.emb_dir)
    gdir = Path(args.globals_dir)
    unit = Path(args.matrix_root) / args.unit
    stats = np.load(unit / "feature_stats.npz")
    mu, sd = stats["mu"].astype(np.float64), stats["sd"].astype(np.float64)
    w_a = np.load(unit / "A" / "w_A.npy").astype(np.float64)
    if "mu_g" in stats.files:
        mu_g = stats["mu_g"].astype(np.float64)
        sd_g = stats["sd_g"].astype(np.float64)
    else:
        # the matrix unit only had the views its arms needed (A/B/BD3z -> zmean);
        # rebuild the zg train statistics exactly as prepare_unit_data would.
        from fit_radius_readout_matrix import stats_fit
        ztr = np.load(Path(args.emb_dir) / "emb_train.npz")
        zg_tr = whiten(ztr["zg"].astype(np.float64))
        mu_g, sd_g = stats_fit(zg_tr, np.arange(zg_tr.shape[0]))
        log("rebuilt zg train stats from emb_train (n=%d)" % zg_tr.shape[0])
    canonical = load_canonical(emb)
    data = {}
    for split in SPLITS:
        z = np.load(emb / ("emb_%s.npz" % split))
        ids = z["ids"].astype(np.int64)
        if not np.array_equal(ids, canonical[split]):
            raise SystemExit("emb ids changed while reading " + split)
        zz = (whiten(z["z"].astype(np.float64)) - mu) / sd
        zg = (whiten(z["zg"].astype(np.float64)) - mu_g) / sd_g
        g = np.load(gdir / ("globals_%s.npz" % split))
        if not np.array_equal(g["ids"].astype(np.int64), ids):
            raise SystemExit("globals ids do not match emb ids for " + split)
        G = g["G"].astype(np.float64)
        G = (G - mu_g) / sd_g
        data[split] = {
            "z": zz.astype(np.float32),
            "zg": zg.astype(np.float32),
            "meang": G.mean(axis=1).astype(np.float32),
            "G": G.astype(np.float32),
            "base": (zz @ w_a).astype(np.float32),
            "mass": g["mass"].astype(np.float32),
        }
        log("%s charts=%d G=%s" % (split, ids.size, tuple(G.shape)))
    return canonical, data


def view_of(kind):
    if kind == "mean":
        return "zg"
    if kind == "meang":
        return "meang"
    return "G"


def make_arm(kind, args, states, seed, device):
    torch.manual_seed(int(seed))
    arm = AggArm(kind, dim=512, hidden=args.hidden, heads=args.heads,
                 ff=args.ff, dropout=args.dropout).to(device)
    sd = {}
    sd.update({"f." + k: v.clone() for k, v in states[seed]["f"].items()})
    sd.update({"h." + k: v.clone() for k, v in states[seed]["h"].items()})
    missing = arm.load_state_dict(sd, strict=False)
    if missing.missing_keys:
        pass  # attention/transformer extras keep their seeded init
    return arm


def train_one(kind, args, data, pairs, states, seed):
    device = torch.device(args.device)
    arm = make_arm(kind, args, states, seed, device)
    view = view_of(kind)
    tr = pairs["train"]
    ia = torch.as_tensor(tr["ia"].astype(np.int64), device=device)
    ib = torch.as_tensor(tr["ib"].astype(np.int64), device=device)
    yy = torch.as_tensor(tr["y"], dtype=torch.float32, device=device)
    ww = torch.as_tensor(tr["w"], dtype=torch.float32, device=device)
    Z = {s: torch.as_tensor(data[s]["z"], device=device) for s in SPLITS}
    G = {s: torch.as_tensor(data[s][view], device=device) for s in SPLITS}
    B = {s: torch.as_tensor(data[s]["base"], device=device) for s in SPLITS}

    def scores(split, charts=None):
        zz, gg, bb = Z[split], G[split], B[split]
        if charts is None:
            charts = torch.arange(zz.shape[0], device=device)
        out = torch.empty(zz.shape[0], dtype=torch.float32, device=device)
        step = 4096
        with torch.no_grad():
            for i in range(0, charts.numel(), step):
                c = charts[i:i + step]
                out[c] = bb[c] + arm(zz[c], gg[c])
        return out

    n = len(tr["y"])
    spe = max(1, n // args.batch_pairs)
    opt = torch.optim.AdamW(arm.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, spe * args.epochs), eta_min=args.lr * 0.05)
    rng = np.random.default_rng(int(seed))
    best = {"rec": float("inf"), "ep": -1, "state": None}
    bad = 0
    curves = []
    va = pairs["val"]
    t0 = time.time()
    for ep in range(args.epochs):
        arm.train()
        perm = rng.permutation(n)
        ep_loss = 0.0
        nstep = 0
        for s in range(spe):
            sel = perm[s * args.batch_pairs:(s + 1) * args.batch_pairs]
            a, b = ia[sel], ib[sel]
            uniq = torch.unique(torch.cat([a, b]))
            res = arm(Z["train"][uniq], G["train"][uniq])
            full = torch.zeros(Z["train"].shape[0], dtype=res.dtype, device=device)
            full = full.index_copy(0, uniq, res)
            logit = (B["train"][b] + full[b]) - (B["train"][a] + full[a])
            loss = (ww[sel] * F.binary_cross_entropy_with_logits(
                logit, yy[sel], reduction="none")).sum() / ww[sel].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(arm.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            nstep += 1
        arm.eval()
        xv = scores("val").cpu().numpy().astype(np.float64)
        beta, mv = eval_pairs(xv, pairs["val"])
        rec = float(mv["record"])
        curves.append({"epoch": ep + 1, "train_loss": ep_loss / max(1, nstep),
                       "val_record": rec, "val_beta": beta})
        log("  %s seed=%d ep=%d train=%.5f val=%.6f beta=%.4f (%.0fs)"
            % (kind, seed, ep + 1, ep_loss / max(1, nstep), rec, beta, time.time() - t0))
        if rec < best["rec"] - 1e-6:
            best = {"rec": rec, "ep": ep,
                    "state": {k: v.detach().clone() for k, v in arm.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best["state"] is None:
        raise SystemExit("no early-stop state for %s seed=%d" % (kind, seed))
    arm.load_state_dict(best["state"])
    arm.eval()
    out = {"arm": kind, "seed": int(seed), "best_ep": best["ep"] + 1,
           "curves": curves, "scores": {}}
    for split in ("val", "test"):
        out["scores"][split] = scores(split).cpu().numpy().astype(np.float64)
    bv, mv = eval_pairs(out["scores"]["val"], pairs["val"])
    mt = metrics(out["scores"]["test"], pairs["test"]["ia"], pairs["test"]["ib"],
                 pairs["test"]["y"], pairs["test"]["w"], pairs["test"]["pp"], bv)
    out["val"] = {"beta": bv, "metrics": mv}
    out["test"] = {"beta": bv, "metrics": mt}
    return arm, out


# === PART3 ===

def main():
    ap = argparse.ArgumentParser(description="E4 global-token aggregation readouts")
    ap.add_argument("--matrix-root", type=Path, required=True)
    ap.add_argument("--unit", default="l512/ep08")
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--globals-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", default="mean,meang,softmax,transformer")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    canonical, data = prepare(args)
    pairs = build_pairs(Path(args.split_table), canonical)
    states_payload = torch.load(Path(args.matrix_root) / "init_states.pt",
                                map_location="cpu", weights_only=False)
    states = states_payload["states"]
    log("canonical init sha256=%s" % str(states_payload.get("init_hash"))[:16])
    seeds = [int(x) for x in args.seeds.split(",")]
    config = {"schema": "dcr.e4_global_aggregation.v1", "args": vars(args),
              "matrix_root": str(args.matrix_root), "unit": args.unit,
              "fit": args.fit if hasattr(args, "fit") else None,
              "pairs": {s: pairs[s]["n_pairs"] for s in SPLITS},
              "charts": {s: len(canonical[s]) for s in SPLITS}}
    config.pop("fit", None)
    (outdir / "run_config.json").write_text(json.dumps(config, indent=1, default=str) + chr(10))
    results = {}
    for kind in [x.strip() for x in args.arms.split(",") if x.strip()]:
        adir = outdir / kind
        per_seed, seed_scores = [], {s: [] for s in SPLITS}
        for seed in seeds:
            arm, res = train_one(kind, args, data, pairs, states, seed)
            sdir = adir / ("s%02d" % seed)
            sdir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": arm.state_dict(), "arm": kind, "seed": seed,
                        "best_ep": res["best_ep"]}, sdir / "head.pt")
            (sdir / "curves.json").write_text(json.dumps(res["curves"], indent=1) + chr(10))
            for split in ("val", "test"):
                pd.DataFrame({"beatmap_id": canonical[split],
                              "x": res["scores"][split]}).to_parquet(
                    sdir / ("scores_%s.parquet" % split), index=False)
                seed_scores[split].append(res["scores"][split])
            meta = {"arm": kind, "seed": seed, "best_ep": res["best_ep"],
                    "val": res["val"], "test": res["test"]}
            (sdir / "metrics_seed.json").write_text(json.dumps(meta, indent=1) + chr(10))
            per_seed.append(meta)
            log("%s seed=%d best_ep=%d test_record=%.6f"
                % (kind, seed, res["best_ep"], res["test"]["metrics"]["record"]))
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
        enmeta = {"arm": kind, "seeds": seeds,
                  "val": {"beta": erep["val"][0], "metrics": erep["val"][1]},
                  "test": {"beta": erep["test"][0], "metrics": erep["test"][1]}}
        (edir / "metrics_ensemble.json").write_text(json.dumps(enmeta, indent=1) + chr(10))
        results[kind] = {"seeds": per_seed, "ensemble": enmeta}
        log("%s ENSEMBLE test_record=%.6f beta=%.4f"
            % (kind, enmeta["test"]["metrics"]["record"], enmeta["test"]["beta"]))
    (outdir / "results.json").write_text(json.dumps(results, indent=1) + chr(10))
    ref = Path(args.matrix_root) / "results.json"
    if ref.exists() and "mean" in results:
        mtx = json.loads(ref.read_text())
        key = args.unit.split("/")
        try:
            bd3 = mtx[key[0]][key[1]]["BD3"]["ensemble"]
            repl = results["mean"]["ensemble"]
            check = {"matrix_BD3_test": float(bd3["test"]["record"]),
                     "mean_arm_test": float(repl["test"]["metrics"]["record"]),
                     "delta": float(repl["test"]["metrics"]["record"]
                                    - bd3["test"]["record"])}
            (outdir / "bd3_replay_check.json").write_text(
                json.dumps(check, indent=1) + chr(10))
            log("BD3 replay check: matrix=%.6f mean_arm=%.6f delta=%+.6f"
                % (check["matrix_BD3_test"], check["mean_arm_test"], check["delta"]))
        except (KeyError, TypeError):
            log("matrix results.json present but BD3 entry missing; skip replay check")
    log("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())