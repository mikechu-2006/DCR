#!/usr/bin/env python3
"""Level A: post-hoc scan of chart aggregations on top of the token MLP.

The per-token difficulty d_i = g(v_i) comes from the already trained mlp_pool
heads (mean aggregation); this scan changes only the aggregation operator, so
it is cheap and post-hoc (g is not adapted to the new aggregation).  The
selected candidates are then retrained end-to-end in Level B.

Aggregations follow the project's existing implementations:

* threshold pooling (dcr/threshold_pool.py, docs/threshold_pooling_results.md):
      solve  sum_i p_i (d_i - x)_+ = delta * P
      x = max_{k:W_k>0} (S_k - delta*P) / W_k,  d sorted descending,
  with delta scanned in units of the train-token std of d (delta = kappa*sigma).
  delta -> large gives x = weighted mean - delta (BT-invariant = mean endpoint).
* Lp aggregation (scripts/step2_chart_encoder.LpHead convention):
      s_i = max(d_i, 0),  x = (sum_i p_i s_i^p / sum_i p_i)^(1/p)
  with the power p scanned on val (project default power 8).

Usage:
  python scripts/scan_agg_ext.py --token-dir results/e3_e4/token_states \
    --emb-dir results/e3_e4/emb/l512/ep08 --matrix-root results/e3_e4/matrix \
    --heads-dir results/e3_e4/pool_mlp --out-dir results/e3_e4/agg_ext \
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

from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402
from fit_radius_readout_matrix import MLP, whiten  # noqa: E402

SPLITS = ("train", "val", "test")
DIM = 512
LP_POWERS = (1.0, 2.0, 4.0, 8.0)
# delta is scanned in units of the train-token std sigma_r; the previous
# threshold-pooling probe scanned delta in absolute d units (0.01-1.0, best 0.1
# at its own d scale), so we scan the full mean->max curve plus the delta=10*sigma
# endpoint, which must equal the judgement-weighted mean (G0 check).
TP_KAPPAS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)


def log(msg):
    print("[agg-ext] " + str(msg), flush=True)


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


def load_token_cache(token_dir: Path, canonical: dict, device):
    token_dir = Path(token_dir)
    charts = pd.read_parquet(token_dir / "charts.parquet").sort_values("beatmap_id")
    charts = charts.reset_index(drop=True)
    chart_ids = charts["beatmap_id"].astype(np.int64).to_numpy()
    row_start = charts["row_start"].astype(np.int64).to_numpy()
    n_rows = charts["n_rows"].astype(np.int64).to_numpy()
    mass = charts["mass"].astype(np.float32).to_numpy()
    n = int(n_rows.sum())
    h_path = token_dir / "h.bin"
    mm = np.memmap(h_path, dtype=np.float16, mode="r")
    if int(mm.size) != n * DIM:
        raise SystemExit("h.bin size mismatch")
    h = torch.empty((n, DIM), dtype=torch.float16, device=device)
    step = 1_000_000
    for a in range(0, n, step):
        b = min(n, a + step)
        block = np.array(mm[a * DIM:b * DIM]).reshape(b - a, DIM)
        h[a:b].copy_(torch.from_numpy(block))
    del mm
    idx = pd.read_parquet(token_dir / "index.parquet", columns=["p_i", "row"])
    if not np.array_equal(idx["row"].to_numpy(np.int64), np.arange(n)):
        raise SystemExit("index rows are not sequential")
    p = torch.as_tensor(idx["p_i"].to_numpy(np.float32), device=device)
    pos = {int(b): i for i, b in enumerate(chart_ids)}
    slices = {}
    for split in SPLITS:
        ids = canonical[split]
        missing = [int(b) for b in ids if int(b) not in pos]
        if missing:
            raise SystemExit("token cache missing %d charts (first %s)"
                             % (len(missing), missing[:5]))
        sl = np.asarray([pos[int(b)] for b in ids], np.int64)
        slices[split] = {"row_start": row_start[sl], "n_rows": n_rows[sl],
                         "mass": mass[sl]}
    log("token cache rows=%d charts=%d" % (n, len(chart_ids)))
    return {"h": h, "p": p, "slices": slices, "n_rows": n_rows,
            "row_start": row_start, "device": device}


def token_difficulty(head_path: Path, cache, device, chunk=2_000_000):
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    model = MLP(DIM, 128).to(device)
    model.load_state_dict(head["state_dict"])
    model.eval()
    n = cache["h"].shape[0]
    out = np.empty(n, dtype=np.float16)
    with torch.no_grad():
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            hv = cache["h"][a:b]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                r = model(hv)
            out[a:b] = r.float().cpu().numpy().astype(np.float16)
    return out, model


def aggregate_split(r_all, p_all, sl, sigma, lps, kappas):
    starts = sl["row_start"]
    nr = sl["n_rows"]
    n = len(nr)
    mean = np.empty(n, np.float64)
    lp = {pw: np.empty(n, np.float64) for pw in lps}
    tp = {kap: np.empty(n, np.float64) for kap in kappas}
    deltas = {kap: float(kap) * float(sigma) for kap in kappas}
    for i in range(n):
        a = int(starts[i])
        b = a + int(nr[i])
        r = r_all[a:b].astype(np.float64)
        p = p_all[a:b].astype(np.float64)
        P = p.sum()
        mean[i] = float((p * r).sum() / P)
        s = np.maximum(r, 0.0)
        for pw in lps:
            lp[pw][i] = float(((p * np.power(s, pw)).sum() / P) ** (1.0 / pw))
        order = np.argsort(-r, kind="stable")
        rs = r[order]
        ws = p[order]
        W = np.cumsum(ws)
        S = np.cumsum(ws * rs)
        for kap in kappas:
            tp[kap][i] = float(np.max((S - deltas[kap] * P) / W))
    return mean, lp, tp


def prepare_base(args, canonical):
    unit = Path(args.matrix_root) / args.unit
    stats = np.load(unit / "feature_stats.npz")
    mu, sd = stats["mu"].astype(np.float64), stats["sd"].astype(np.float64)
    w_a = np.load(unit / "A" / "w_A.npy").astype(np.float64)
    emb = Path(args.emb_dir)
    out = {}
    for split in SPLITS:
        z = np.load(emb / ("emb_%s.npz" % split))
        if not np.array_equal(z["ids"].astype(np.int64), canonical[split]):
            raise SystemExit("emb ids changed for " + split)
        zz = (whiten(z["z"].astype(np.float64)) - mu) / sd
        out[split] = (zz @ w_a).astype(np.float64)
    return out


def eval_variant(base, phi, pairs):
    xv = base["val"] + phi["val"]
    xt = base["test"] + phi["test"]
    bv, _ = fit_beta(xv, pairs["val"]["ia"], pairs["val"]["ib"],
                     pairs["val"]["y"], pairs["val"]["w"])
    mv = metrics(xv, pairs["val"]["ia"], pairs["val"]["ib"],
                 pairs["val"]["y"], pairs["val"]["w"], pairs["val"]["pp"], bv)
    mt = metrics(xt, pairs["test"]["ia"], pairs["test"]["ib"],
                 pairs["test"]["y"], pairs["test"]["w"], pairs["test"]["pp"], bv)
    return {"beta": float(bv), "val_record": float(mv["record"]),
            "test_record": float(mt["record"]),
            "val_pair": float(mv["pair"]), "test_pair": float(mt["pair"])}


def main():
    ap = argparse.ArgumentParser(description="Level A aggregation scan")
    ap.add_argument("--token-dir", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--matrix-root", type=Path, required=True)
    ap.add_argument("--unit", default="l512/ep08")
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--heads-dir", type=Path, required=True,
                    help="dir containing mlp_pool/s{seed}/head.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=2_000_000)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    canonical = load_canonical(Path(args.emb_dir))
    pairs = build_pairs(Path(args.split_table), canonical)
    base = prepare_base(args, canonical)
    cache = load_token_cache(Path(args.token_dir), canonical, device)
    seeds = [int(x) for x in args.seeds.split(",")]
    lps = LP_POWERS
    kappas = TP_KAPPAS
    phi = {}   # variant -> seed -> split -> array
    sigma = {}
    t0 = time.time()
    for seed in seeds:
        head = Path(args.heads_dir) / "mlp_pool" / ("s%02d" % seed) / "head.pt"
        log("seed %d head=%s" % (seed, head))
        r_all, _ = token_difficulty(head, cache, device, chunk=args.chunk)
        np.save(outdir / ("r_s%02d.npy" % seed), r_all)
        srows = cache["slices"]["train"]["row_start"]
        nr = cache["slices"]["train"]["n_rows"]
        n_tok = 0
        s1 = 0.0
        s2 = 0.0
        for a, k in zip(srows, nr):
            r = r_all[int(a):int(a) + int(k)].astype(np.float64)
            n_tok += int(k)
            s1 += float(r.sum())
            s2 += float((r * r).sum())
        mu = s1 / n_tok
        sig = float(np.sqrt(max(1e-12, s2 / n_tok - mu * mu)))
        sigma[str(seed)] = sig
        log("seed %d sigma_r=%.5f (train tokens %d)" % (seed, sig, n_tok))
        p_np = cache["p"].cpu().numpy()
        for split in SPLITS:
            mean, lp, tp = aggregate_split(r_all, p_np, cache["slices"][split],
                                           sig, lps, kappas)
            phi.setdefault("mean", {}).setdefault(seed, {})[split] = mean
            for pw in lps:
                phi.setdefault("lp_p%d" % int(pw) if pw == int(pw) else "lp_p%g" % pw,
                               {}).setdefault(seed, {})[split] = lp[pw]
            for kap in kappas:
                phi.setdefault("tp_k%g" % kap, {}).setdefault(seed, {})[split] = tp[kap]
        log("seed %d aggregation done (%.1fs)" % (seed, time.time() - t0))
    results = {"seeds": seeds, "sigma_r": sigma,
               "lp_powers": list(lps), "tp_kappas": list(kappas),
               "note": ("Level A post-hoc scan on the frozen mlp_pool heads; "
                        "tp = dcr/threshold_pool.threshold_pool with delta=kappa*sigma_r; "
                        "lp = ReLU token difficulty + judgement-weighted Lp mean"),
               "variants": {}}
    for name in sorted(phi):
        per_seed = {}
        for seed in seeds:
            per_seed[str(seed)] = eval_variant(base, phi[name][seed], pairs)
        ens = {split: np.mean([phi[name][seed][split] for seed in seeds], axis=0)
               for split in ("val", "test")}
        ens_rep = eval_variant(base, ens, pairs)
        results["variants"][name] = {"per_seed": per_seed, "ensemble": ens_rep}
        log("%-10s ens val=%.6f test=%.6f (dtest vs mean TBD)"
            % (name, ens_rep["val_record"], ens_rep["test_record"]))
    ref = results["variants"]["mean"]["ensemble"]
    for name, v in results["variants"].items():
        e = v["ensemble"]
        e["delta_val_vs_mean"] = e["val_record"] - ref["val_record"]
        e["delta_test_vs_mean"] = e["test_record"] - ref["test_record"]
    (outdir / "levelA_scan.json").write_text(json.dumps(results, indent=1) + chr(10))
    rows = sorted(results["variants"].items(), key=lambda kv: kv[1]["ensemble"]["val_record"])
    lines = ["# Level A aggregation scan (post-hoc on mlp_pool heads)", "",
             "| variant | val record | test record | d val vs mean | d test vs mean |",
             "|---|---:|---:|---:|---:|"]
    for name, v in rows:
        e = v["ensemble"]
        lines.append("| %s | %.6f | %.6f | %+.6f | %+.6f |"
                     % (name, e["val_record"], e["test_record"],
                        e["delta_val_vs_mean"], e["delta_test_vs_mean"]))
    lines.append("")
    lines.append("sigma_r: " + ", ".join("%s=%.5f" % (k, v) for k, v in sigma.items()))
    (outdir / "summary.md").write_text(chr(10).join(lines) + chr(10))
    log("wrote " + str(outdir / "levelA_scan.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
