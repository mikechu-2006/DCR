#!/usr/bin/env python3
"""Arm C: learned intra-chart token weights over frozen S512-L token states.

    a_i   = u^T LayerNorm(h_i)                     (fixed LayerNorm, no affine)
    alpha = softmax_i( log p_i + a_i )             (one softmax over the whole chart)
    z     = sum_i alpha_i h_i
    x     = w_A^T ((z/||z||) - mu) / sd            (A's frozen head and statistics)

Only u (512 parameters) is trained, with the same record-weighted BT pairs as arm
A.  u = 0 reproduces arm A exactly.  Chart token slices come from
scripts/extract_full_chart_token_states.py (h.bin + charts/index parquet).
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


def log(msg):
    print(f"[armC] {msg}", flush=True)


class TokenStore:
    """Per-chart contiguous token slices spread over one or more shards."""

    def __init__(self, token_dir: Path, split: str, dim: int):
        self.dim = dim
        shards = []
        for mf in sorted(token_dir.glob("manifest*.json")):
            meta = json.loads(mf.read_text())
            sfx = "" if meta.get("num_shards", 1) == 1 else f"_s{meta['shard_index']}"
            hpath = token_dir / f"h{sfx}.bin"
            cpath = token_dir / f"charts{sfx}.parquet"
            if not hpath.exists():
                continue
            n_rows = hpath.stat().st_size // (dim * np.dtype(np.float16).itemsize)
            h = np.memmap(hpath, dtype=np.float16, mode="r", shape=(n_rows, dim))
            charts = pd.read_parquet(cpath)
            p_col = np.log(np.maximum(
                pd.read_parquet(token_dir / f"index{sfx}.parquet", columns=["p_i"])["p_i"].to_numpy(np.float32),
                1e-12)).astype(np.float32)
            shards.append({"h": h, "charts": charts, "logp": p_col})
        rows = []
        for si, s in enumerate(shards):
            c = s["charts"]
            c = c[c.split == split]
            for bid, st, ln in zip(c.beatmap_id.to_numpy(np.int64),
                                   c.row_start.to_numpy(np.int64),
                                   c.n_rows.to_numpy(np.int64)):
                rows.append((bid, si, st, ln))
        rows.sort(key=lambda r: r[0])
        self.shards = shards
        self.bids = np.asarray([r[0] for r in rows], np.int64)
        self.shard = np.asarray([r[1] for r in rows], np.int32)
        self.start = np.asarray([r[2] for r in rows], np.int64)
        self.length = np.asarray([r[3] for r in rows], np.int64)
        self.index = {int(b): i for i, b in enumerate(self.bids)}
        self.n = len(self.bids)

    def subset(self, bids):
        keep = [self.index[int(b)] for b in bids]
        out = TokenStore.__new__(TokenStore)
        out.dim = self.dim
        out.shards = self.shards
        out.bids = self.bids[keep]
        out.shard = self.shard[keep]
        out.start = self.start[keep]
        out.length = self.length[keep]
        out.index = {int(b): i for i, b in enumerate(out.bids)}
        out.n = len(out.bids)
        return out

    def gather(self, idxs):
        parts, lp = [], []
        for i in idxs:
            si = int(self.shard[i])
            st, ln = int(self.start[i]), int(self.length[i])
            parts.append(np.asarray(self.shards[si]["h"][st:st + ln]))
            lp.append(self.shards[si]["logp"][st:st + ln])
        H = np.concatenate(parts)
        logp = np.concatenate(lp)
        C = np.repeat(np.arange(len(idxs), dtype=np.int64),
                      np.asarray([int(self.length[i]) for i in idxs], np.int64))
        return H.astype(np.float32), logp, C


def chunk_stats(u, H, C, logp, n_charts, dim, want_nbar=False):
    Ht = torch.from_numpy(H)
    ct = torch.from_numpy(C)
    n = F.layer_norm(Ht, (dim,))
    a = n @ u + torch.from_numpy(logp)
    mx = torch.full((n_charts,), -1e30, dtype=torch.float32)
    mx.scatter_reduce_(0, ct, a, reduce="amax", include_self=True)
    e = torch.exp(a - mx[ct])
    ssum = torch.zeros(n_charts, dtype=torch.float32).index_add_(0, ct, e)
    alpha = e / ssum[ct]
    z = torch.zeros(n_charts, dim, dtype=torch.float32).index_add_(0, ct, alpha[:, None] * Ht)
    if not want_nbar:
        return z, None, None, None
    nbar = torch.zeros(n_charts, dim, dtype=torch.float32).index_add_(0, ct, alpha[:, None] * n)
    return z, nbar, alpha, (Ht, ct, n)


def make_chunks(n, k):
    return [np.arange(i, min(i + k, n)) for i in range(0, n, k)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--token-dir", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--a-run", type=Path, required=True, help="arm A run dir (w.npy next to feature_stats.npz)")
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lam-grid", default="1e-4,1e-3,1e-2")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--maxiter", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk-charts", type=int, default=96)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--val-ids", type=Path, default=None)
    ap.add_argument("--limit-charts", type=int, default=0)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    lams = [float(x) for x in args.lam_grid.split(",") if x.strip()]

    stats = np.load(args.a_run.parent / "feature_stats.npz")
    mu, sd = stats["mu"].astype(np.float64), stats["sd"].astype(np.float64)
    w_a = np.load(args.a_run / "w.npy").astype(np.float64)
    dim = len(w_a)

    split_df = pd.read_parquet(args.split_table)
    pairs, emb_ids = {}, {}
    for split in ("train", "val", "test"):
        z = np.load(args.emb_dir / f"emb_{split}.npz")
        ids = z["ids"].astype(np.int64)
        emb_ids[split] = ids
        cmap = {int(b): i for i, b in enumerate(ids)}
        sub = split_df[split_df.split == split]
        sub = sub[sub.beatmap_id.astype(int).isin(cmap)].reset_index(drop=True)
        cap = args.max_pairs if split == "train" else 0
        ia, ib, y, w, pp = pair_arrays(sub, cmap, cap, args.seed)
        pairs[split] = dict(ia=ia, ib=ib, y=y, w=w, pp=pp, cmap=cmap, sub=sub)
        log(f"{split}: charts={len(ids)} pairs={len(y)}")

    stores = {}
    for split in ("train", "val", "test"):
        stores[split] = TokenStore(args.token_dir, split, dim)
        log(f"{split}: token charts={stores[split].n}")

    tr_pairs = pairs["train"]
    need_bids = np.unique(np.concatenate([emb_ids["train"][tr_pairs["ia"]],
                                          emb_ids["train"][tr_pairs["ib"]]]))
    tr_store = stores["train"].subset(need_bids)
    remap = {int(b): i for i, b in enumerate(tr_store.bids)}
    ia = np.asarray([remap[int(emb_ids["train"][i])] for i in tr_pairs["ia"]], np.int64)
    ib = np.asarray([remap[int(emb_ids["train"][i])] for i in tr_pairs["ib"]], np.int64)
    y = tr_pairs["y"].astype(np.float64)
    ww = tr_pairs["w"].astype(np.float64)
    log(f"train token charts used={tr_store.n} pairs={len(ia)}")

    tr_chunks = make_chunks(tr_store.n, args.chunk_charts)
    log(f"chunk-charts={args.chunk_charts} train chunks={len(tr_chunks)}")

    def forward_all(store, u):
        u = torch.from_numpy(np.asarray(u, np.float32))
        z = np.zeros((store.n, dim), np.float32)
        for idxs in make_chunks(store.n, args.chunk_charts):
            H, logp, C = store.gather(idxs)
            zz, _, _, _ = chunk_stats(u, H, C, logp, len(idxs), dim)
            z[idxs] = zz.numpy()
        return z

    def scores_from_z(z, store, cmap):
        zn = np.maximum(np.linalg.norm(z, axis=1), 1e-9)
        zhat = z / zn[:, None]
        x_chart = ((zhat.astype(np.float64) - mu) / sd) @ w_a
        x = np.full(len(cmap), np.nan)
        for i, b in enumerate(store.bids):
            j = cmap.get(int(b))
            if j is not None:
                x[j] = x_chart[i]
        assert np.isfinite(x).all(), "missing chart score"
        return x, zhat, zn

    def eval_split(store, u, pairs_, beta=None):
        z = forward_all(store, u)
        x, _, _ = scores_from_z(z, store, pairs_["cmap"])
        if beta is None:
            beta, _ = fit_beta(x, pairs_["ia"], pairs_["ib"], pairs_["y"], pairs_["w"])
        return x, beta, metrics(x, pairs_["ia"], pairs_["ib"], pairs_["y"], pairs_["w"], pairs_["pp"], beta)

    def loss_and_grad(u_np, lam):
        u = torch.from_numpy(u_np.astype(np.float32))
        z = np.zeros((tr_store.n, dim), np.float32)
        for idxs in tr_chunks:
            H, logp, C = tr_store.gather(idxs)
            zz, _, _, _ = chunk_stats(u, H, C, logp, len(idxs), dim)
            z[idxs] = zz.numpy()
        zn = np.maximum(np.linalg.norm(z, axis=1), 1e-9)
        zhat = z / zn[:, None]
        zh = zhat.astype(np.float64)
        x = ((zh - mu) / sd) @ w_a
        d = x[ib] - x[ia]
        pl = 1.0 / (1.0 + np.exp(-np.clip(d, -60, 60)))
        loss = float((ww * (np.logaddexp(0.0, d) - y * d)).sum() / ww.sum())
        r = (pl - y) * ww / ww.sum()
        g = np.zeros(len(x), np.float64)
        np.add.at(g, ib, r)
        np.add.at(g, ia, -r)
        # x = (zhat - mu) . (w/sd);  dx/dz = (a - (a.zhat) zhat)/||z||, a = w/sd
        a_vec = w_a / sd
        proj = zh @ a_vec
        V = (a_vec[None, :] - proj[:, None] * zh) / zn[:, None]
        V *= g[:, None]
        du = np.zeros(dim, np.float64)
        for idxs in tr_chunks:
            H, logp, C = tr_store.gather(idxs)
            _, nbar, alpha, (Ht, ct, n) = chunk_stats(u, H, C, logp, len(idxs), dim, want_nbar=True)
            v = torch.from_numpy(V[idxs].astype(np.float32))
            s = (Ht * v[ct]).sum(1)
            wgt = alpha * s
            A = torch.zeros(len(idxs), dim, dtype=torch.float32).index_add_(0, ct, wgt[:, None] * n)
            B = torch.zeros(len(idxs), dtype=torch.float32).index_add_(0, ct, wgt)
            du += (A - nbar * B[:, None]).sum(0).numpy().astype(np.float64)
        du += 2.0 * lam * u_np
        return loss + lam * float(u_np @ u_np), du

    # validation: u=0 must reproduce arm A's scores from the embedding npz
    u_zero = np.zeros(dim, np.float64)
    x0_val, _, m0v = eval_split(stores["val"], u_zero, pairs["val"])
    x0_test, _, m0t = eval_split(stores["test"], u_zero, pairs["test"])
    a_ref = pd.read_parquet(args.a_run / "scores_test.parquet").set_index("beatmap_id")["x"]
    common = [int(b) for b in emb_ids["test"] if int(b) in a_ref.index]
    idx = [pairs["test"]["cmap"][b] for b in common]
    cos = float(np.dot(x0_test[idx], a_ref.loc[common].to_numpy()) /
                (np.linalg.norm(x0_test[idx]) * np.linalg.norm(a_ref.loc[common].to_numpy()) + 1e-12))
    mdiff = float(np.abs(x0_test[idx] - a_ref.loc[common].to_numpy()).max())
    log(f"u=0 vs arm A: cos={cos:.8f} max|diff|={mdiff:.3e} test_record(u0)={m0t['record']:.6f}")

    from scipy.optimize import minimize
    best = None
    for lam in lams:
        t1 = time.time()
        u0 = np.zeros(dim, np.float64)
        nev = [0]

        def fun(u):
            f, g = loss_and_grad(u, lam)
            nev[0] += 1
            if nev[0] % 5 == 0:
                log(f"  lam={lam:g} eval={nev[0]} loss={f:.6f} |u|={np.linalg.norm(u):.4f} elapsed={time.time() - t1:.0f}s")
            return f, g

        r = minimize(fun, u0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=args.maxiter, gtol=1e-9, ftol=1e-12))
        xv, beta, mv = eval_split(stores["val"], r.x, pairs["val"])
        _, _, m0 = eval_split(stores["val"], u0, pairs["val"])
        log(f"lam={lam:g} u0_val={m0['record']:.6f} fit_val={mv['record']:.6f} "
            f"|u|={np.linalg.norm(r.x):.4f} evals={nev[0]} nit={r.nit} sec={time.time() - t1:.0f}")
        rec = {"lam": lam, "val": mv, "val_u0": m0, "nit": int(r.nit),
               "u_norm": float(np.linalg.norm(r.x)), "sec": time.time() - t1}
        if best is None or mv["record"] < best[0]["val"]["record"]:
            best = (rec, r.x.copy())
    rec, u = best
    log(f"best lam={rec['lam']} val={rec['val']['record']:.6f} (u=0: {rec['val_u0']['record']:.6f})")

    if rec["val_u0"]["record"] <= rec["val"]["record"]:
        log("u=0 wins on val; arm C degenerates to A")
        u = np.zeros(dim, np.float64)
        rec["degenerate_to_A"] = True

    res = {"lam": rec["lam"], "u_norm": float(np.linalg.norm(u)), "dim": dim,
           "val_u0_record": rec["val_u0"]["record"], "n_train_pairs": int(len(ia)),
           "u0_vs_A_cos": cos, "u0_vs_A_maxdiff": mdiff, "test_u0": m0t}
    xs = {}
    betas = {}
    for split in ("val", "test"):
        x, beta, m = eval_split(stores[split], u, pairs[split])
        res[split] = m
        betas[split] = beta
        xs[split] = x
    xs["train"], _, _ = eval_split(stores["train"], u, pairs["train"])
    res["beta_val"] = betas["val"]
    if args.val_ids is not None:
        keep = {int(x.strip()) for x in args.val_ids.read_text().splitlines() if x.strip()}
        vsub = pairs["val"]["sub"]
        vsub = vsub[vsub.beatmap_id.astype(int).isin(keep)].reset_index(drop=True)
        cia, cib, cy, cw, cpp = pair_arrays(vsub, pairs["val"]["cmap"], 0, args.seed)
        beta_c, _ = fit_beta(xs["val"], cia, cib, cy, cw)
        res["beta_clean_val"] = beta_c
        res["test_clean_val"] = metrics(xs["test"], pairs["test"]["ia"], pairs["test"]["ib"],
                                        pairs["test"]["y"], pairs["test"]["w"], pairs["test"]["pp"], beta_c)
        log(f"clean-val: test_record={res['test_clean_val']['record']:.6f}")

    for split in ("train", "val", "test"):
        pd.DataFrame({"beatmap_id": emb_ids[split].astype(np.int64),
                      "x": xs[split].astype(np.float64)}).to_parquet(
            out / f"scores_{split}.parquet", index=False)
    np.save(out / "u.npy", u)
    (out / "metrics.json").write_text(json.dumps(res, indent=2) + "\n")
    log(f"DONE test_record={res['test']['record']:.6f} elapsed={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
