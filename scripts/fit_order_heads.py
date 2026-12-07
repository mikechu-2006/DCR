#!/usr/bin/env python3
"""E3: does true block order add anything on top of the frozen B readout?

Trains two paired residual heads on the same frozen full-chart B score:

  inv    -- permutation-invariant over internal blocks (no positional input,
            no causal mask; exactly invariant by construction);
  order  -- additionally sees relative time (t_i relative to the chart head and
            tail as inputs; a learnable signed relative-time bias in attention).

Both heads are trained on the *real* charts and *real* BT labels (a995 split),
with the same train-pair sample, same init clone and same budget.  A positive
control with synthetic labels tests that the pipeline can learn an injected
order dependency (order head should, invariant head cannot).

  python scripts/fit_order_heads.py --mode real ...
  python scripts/fit_order_heads.py --mode positive_control ...
  python scripts/fit_order_heads.py --mode diagnostics ...

Real-mode primary contrast: test record NLL of order - inv (and order - B),
player_id_base cluster paired bootstrap (see analyze_e3_e4.py).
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
from e3_common import BlockHead, BlockStore, assert_chart_ids, residual, save_scores  # noqa: E402


def log(msg):
    print("[e3-head] " + str(msg), flush=True)


def load_canonical(emb_dir: Path):
    out = {}
    for split in ("train", "val", "test"):
        z = np.load(emb_dir / ("emb_%s.npz" % split))
        out[split] = z["ids"].astype(np.int64)
    return out


def build_pairs(split_table: Path, canonical: dict, seed: int = 0,
                cap: int = 2_000_000):
    df = pd.read_parquet(split_table)
    df["beatmap_id"] = df["beatmap_id"].astype(np.int64)
    out = {}
    for split in ("train", "val", "test"):
        ids = canonical[split]
        cmap = {int(b): i for i, b in enumerate(ids)}
        sub = df[df["split"] == split]
        sub = sub[sub["beatmap_id"].isin(cmap)].reset_index(drop=True)
        ia, ib, y, w, pp = pair_arrays(sub, cmap, cap if split == "train" else 0, seed)
        out[split] = {"ia": ia, "ib": ib, "y": y, "w": w, "pp": pp,
                      "n_pairs": int(len(y)), "n_charts": int(len(ids))}
        log("%s pairs=%d charts=%d rows=%d" % (split, len(y), len(ids), len(sub)))
    return out


def make_pair(args, device, seed):
    """Identical-init clone of the invariant and order heads.

    Both heads share the same 6-column input (the invariant head's last two
    columns are forced to zero and never receive gradient, so it is an exact
    function of the order-free features).  The order head starts as an exact
    function of the invariant head: the relative-time input columns are
    zero-weighted and the relative bias is zero.
    """
    kw = dict(d=args.d_model, heads=args.heads, ff=args.d_ff,
              layers=args.layers, dropout=args.dropout, hidden=args.hidden)
    torch.manual_seed(int(seed))
    inv = BlockHead(512, 6, order=False, **kw).to(device)
    torch.manual_seed(int(seed))
    order = BlockHead(512, 6, order=True, **kw).to(device)
    with torch.no_grad():
        inv.inp.weight[:, 4:].zero_()
        order.inp.weight[:, 4:].zero_()
        order.rel_bias.zero_()
    return inv, order


def eval_pairs(x, pr):
    beta, _ = fit_beta(x, pr["ia"], pr["ib"], pr["y"], pr["w"])
    return float(beta), metrics(x, pr["ia"], pr["ib"], pr["y"], pr["w"], pr["pp"], beta)


def train_head(model, args, store_tr, sB_tr, pairs, seed, tag, store_va, sB_va):
    device = store_tr.device
    tr = pairs["train"]
    ia = torch.as_tensor(tr["ia"].astype(np.int64), device=device)
    ib = torch.as_tensor(tr["ib"].astype(np.int64), device=device)
    yy = torch.as_tensor(tr["y"], dtype=torch.float32, device=device)
    ww = torch.as_tensor(tr["w"], dtype=torch.float32, device=device)
    sbt = torch.as_tensor(np.asarray(sB_tr), dtype=torch.float32, device=device)
    n = len(tr["y"])
    spe = max(1, n // args.batch_pairs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, spe * args.epochs), eta_min=args.lr * 0.05)
    rng = np.random.default_rng(int(seed))
    best = {"rec": float("inf"), "ep": -1, "state": None}
    bad = 0
    curves = []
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
            pos, chunks = [], []
            for sel_b, vec, feat, tvec, mask in store_tr.gather(uniq):
                r = model(vec, feat, tvec, mask)
                pos.append(np.asarray(sel_b, np.int64))
                chunks.append(r)
            r_all = torch.cat(chunks)
            out = torch.zeros(len(uniq), dtype=r_all.dtype, device=device)
            out = out.index_copy(0, torch.as_tensor(np.concatenate(pos), device=device), r_all)
            ra = out[torch.as_tensor(inv[: len(a)], device=device)]
            rb = out[torch.as_tensor(inv[len(a):], device=device)]
            logit = (sbt[b] + rb) - (sbt[a] + ra)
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
        xv = score_split(model, store_va, sB_va)
        beta, mv = eval_pairs(xv, pairs["val"])
        rec = float(mv["record"])
        curves.append({"epoch": ep + 1, "train_loss": ep_loss / max(1, nstep),
                       "val_record": rec, "val_beta": beta})
        log("  %s ep=%d train=%.5f val=%.6f beta=%.4f (%.0fs)"
            % (tag, ep + 1, ep_loss / max(1, nstep), rec, beta, time.time() - t0))
        if rec < best["rec"] - 1e-6:
            best = {"rec": rec, "ep": ep,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best["state"] is None:
        raise SystemExit("no early-stopping state for " + tag)
    model.load_state_dict(best["state"])
    return best, curves


def score_split(model, store, sB):
    chart_idx = np.arange(store.n_charts, dtype=np.int64)
    r = residual(model, store, chart_idx).cpu().numpy().astype(np.float64)
    return np.asarray(sB, np.float64) + r


def run_real(args, canonical, pairs):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    stores, sBs = {}, {}
    bdir = Path(args.bscores_dir)
    for split in ("train", "val", "test"):
        st = BlockStore(Path(args.blocks_dir) / ("blocks_%s.npz" % split),
                        order=True, device=device)
        assert_chart_ids(st, canonical[split], split)
        sc = pd.read_parquet(bdir / ("b_scores_%s.parquet" % split))
        sc = sc.set_index("beatmap_id")["x"].reindex(canonical[split])
        if not np.isfinite(sc.to_numpy(np.float64)).all():
            raise SystemExit("missing B scores for split " + split)
        stores[split] = st
        sBs[split] = sc.to_numpy(np.float64)
        log("%s: charts=%d blocks=%d Kmean=%.2f Kmax=%d all_full=%d"
            % (split, st.n_charts, int(st.K.sum()), float(st.K.mean()),
               int(st.K.max()), int(st.all_full.sum())))
    meta = {"mode": "real", "blocks_dir": args.blocks_dir,
            "bscores_dir": args.bscores_dir, "seeds": args.seed,
            "d_model": args.d_model, "layers": args.layers, "heads": args.heads,
            "d_ff": args.d_ff, "hidden": args.hidden, "dropout": args.dropout,
            "epochs": args.epochs, "patience": args.patience,
            "batch_pairs": args.batch_pairs, "lr": args.lr, "wd": args.wd,
            "pairs": {s: pairs[s]["n_pairs"] for s in pairs},
            "charts": {s: stores[s].n_charts for s in stores}}
    for seed in [int(x) for x in args.seed.split(",")]:
        inv, order = make_pair(args, device, seed)
        arms = {"inv": inv, "order": order}
        for arm in args.arms.split(","):
            arm = arm.strip()
            if arm not in arms:
                continue
            model = arms[arm]
            adir = out / arm / ("s%02d" % seed)
            adir.mkdir(parents=True, exist_ok=True)
            best, curves = train_head(model, args, stores["train"], sBs["train"],
                                      pairs, seed, tag="%s/seed%d" % (arm, seed),
                                      store_va=stores["val"], sB_va=sBs["val"])
            torch.manual_seed(seed)
            torch.save({"state_dict": model.state_dict(), "meta": meta,
                        "arm": arm, "seed": seed, "best_ep": best["ep"] + 1},
                       adir / "head.pt")
            (adir / "curves.json").write_text(json.dumps(curves, indent=1) + chr(10))
            res = {}
            xs = {}
            for split in ("val", "test"):
                xs[split] = score_split(model, stores[split], sBs[split])
                save_scores(adir / ("scores_%s.parquet" % split),
                            canonical[split], xs[split])
            bv, mv = eval_pairs(xs["val"], pairs["val"])
            mt = metrics(xs["test"], pairs["test"]["ia"], pairs["test"]["ib"],
                         pairs["test"]["y"], pairs["test"]["w"],
                         pairs["test"]["pp"], bv)
            res["val"] = {"beta": bv, "metrics": mv}
            res["test"] = {"beta": bv, "metrics": mt}
            (adir / "metrics_seed.json").write_text(
                json.dumps({"arm": arm, "seed": seed, "best_ep": best["ep"] + 1,
                            "val": res["val"], "test": res["test"]}, indent=1) + chr(10))
            log("%s seed=%d best_ep=%d test_record=%.6f"
                % (arm, seed, best["ep"] + 1, res["test"]["metrics"]["record"]))
    return 0


def _pc_cache(path, K0, device):
    """Charts with at least K0 full 30 s blocks; synthetic uniform slot times."""
    z = np.load(path)
    ids = z["ids"].astype(np.int64)
    vec = z["vec"].astype(np.float32)
    mass = z["mass"].astype(np.float32)
    ntok = z["ntok"].astype(np.float32)
    starts = np.concatenate([[0], np.flatnonzero(np.diff(ids)) + 1])
    counts = np.diff(np.concatenate([starts, [len(ids)]]))
    V, M, keep_ids = [], [], []
    for ci in range(len(starts)):
        a = int(starts[ci])
        e = a + int(counts[ci])
        full = np.flatnonzero(ntok[a:e] == 1500.0)
        if full.size < K0:
            continue
        sel = a + full[:K0]
        V.append(vec[sel])
        M.append(mass[sel])
        keep_ids.append(int(ids[a]))
    if not V:
        raise SystemExit("no charts with %d full blocks in %s" % (K0, path))
    n = len(V)
    slot = (np.arange(K0, dtype=np.float32) + 0.5) * 30.0
    data = {"ids": np.asarray(keep_ids, np.int64), "n": n,
            "vec": torch.as_tensor(np.stack(V).astype(np.float16), device=device),
            "mass": torch.as_tensor(np.stack(M).astype(np.float32), device=device),
            "time": torch.as_tensor(np.tile(slot, (n, 1)), device=device),
            "dur": torch.full((n,), float(K0) * 30.0, dtype=torch.float32, device=device),
            "mask": torch.ones(n, K0, dtype=torch.bool, device=device)}
    data["ntok"] = torch.full((n, K0), 1500.0, dtype=torch.float32, device=device)
    return data


def pc_feat(mass, ntok, time, dur):
    B, K = mass.shape
    first = torch.zeros(B, K, dtype=mass.dtype, device=mass.device)
    last = torch.zeros(B, K, dtype=mass.dtype, device=mass.device)
    first[:, 0] = 1.0
    last[:, -1] = 1.0
    return torch.stack([torch.log1p(mass), ntok / 1500.0, first, last,
                        time / 60.0, (dur[:, None] - time) / 60.0], dim=-1)


def pc_forward(model, data, idx, perm):
    vec = data["vec"].index_select(0, idx)
    mass = data["mass"].index_select(0, idx)
    ntok = data["ntok"].index_select(0, idx)
    time = data["time"].index_select(0, idx)
    dur = data["dur"].index_select(0, idx)
    mask = data["mask"].index_select(0, idx)
    di = perm.unsqueeze(-1).expand(-1, -1, vec.shape[-1])
    gvec = torch.gather(vec, 1, di).float()
    gmass = torch.gather(mass, 1, perm)
    gntok = torch.gather(ntok, 1, perm)
    feat = pc_feat(gmass, gntok, time, dur)
    return model(gvec, feat, time, mask)


def pc_perms(n, K0, rng, device):
    p = np.tile(np.arange(K0, dtype=np.int64), (n, 1))
    for j in range(n):
        p[j, 1:K0 - 1] = rng.permutation(K0 - 2) + 1
    return torch.as_tensor(p, device=device)


def run_positive_control(args):
    device = torch.device(args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    K0 = int(args.pc_k)
    tr = _pc_cache(Path(args.blocks_dir) / "blocks_train.npz", K0, device)
    va = _pc_cache(Path(args.blocks_dir) / "blocks_val.npz", K0, device)
    log("positive control K0=%d train_charts=%d val_charts=%d" % (K0, tr["n"], va["n"]))
    win = [K0 - 5, K0 - 4, K0 - 3]
    rng = np.random.default_rng(0)

    def labels(data, idx, pA, pB):
        mA = torch.gather(data["mass"].index_select(0, idx), 1, pA)[:, win]
        mB = torch.gather(data["mass"].index_select(0, idx), 1, pB)[:, win]
        rA = mA.max(dim=1).values
        rB = mB.max(dim=1).values
        y = torch.where(rA > rB, 1.0, torch.where(rA < rB, 0.0, 0.5))
        return y, rA, rB

    seed = int(args.seed)
    inv, order = make_pair(args, device, seed)
    # dummy store only used for .device / hyperparameters
    models = {"inv": inv, "order": order}
    for arm in args.arms.split(","):
        arm = arm.strip()
        model = models[arm]
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        n = tr["n"]
        b = int(args.batch_pairs)
        spe = max(1, n // b)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, spe * args.epochs), eta_min=args.lr * 0.05)
        best = {"nll": float("inf"), "ep": -1, "state": None}
        curves = []
        for ep in range(args.epochs):
            model.train()
            perm_c = rng.permutation(n)
            tot, cnt = 0.0, 0
            for s in range(spe):
                idx_np = perm_c[s * b:(s + 1) * b]
                idx = torch.as_tensor(idx_np, device=device)
                pA = pc_perms(len(idx_np), K0, rng, device)
                pB = pc_perms(len(idx_np), K0, rng, device)
                y, _, _ = labels(tr, idx, pA, pB)
                ra = pc_forward(model, tr, idx, pA)
                rb = pc_forward(model, tr, idx, pB)
                loss = F.binary_cross_entropy_with_logits(ra - rb, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach())
                cnt += 1
            model.eval()
            vperm = np.random.default_rng(12345).permutation(va["n"])[: min(2000, va["n"])]
            vidx = torch.as_tensor(vperm, device=device)
            pA = pc_perms(len(vperm), K0, np.random.default_rng(7), device)
            pB = pc_perms(len(vperm), K0, np.random.default_rng(8), device)
            y, _, _ = labels(va, vidx, pA, pB)
            with torch.no_grad():
                ra = pc_forward(model, va, vidx, pA)
                rb = pc_forward(model, va, vidx, pB)
                nll = float(F.binary_cross_entropy_with_logits(ra - rb, y))
                pred = (ra > rb).float()
                acc = float(((pred == y) & (y != 0.5)).float().sum()
                            / max(1, int((y != 0.5).sum())))
            curves.append({"epoch": ep + 1, "train_loss": tot / max(1, cnt),
                           "val_nll": nll, "val_acc": acc})
            log("  pc %s ep=%d train=%.5f val_nll=%.5f val_acc=%.4f"
                % (arm, ep + 1, tot / max(1, cnt), nll, acc))
            if nll < best["nll"] - 1e-6:
                best = {"nll": nll, "ep": ep,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if best["state"] is None:
            raise SystemExit("no positive-control state for " + arm)
        model.load_state_dict(best["state"])
        adir = out / arm
        adir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "arm": arm, "K0": K0,
                    "best_ep": best["ep"] + 1, "val_nll": best["nll"]},
                   adir / "head.pt")
        (adir / "curves.json").write_text(json.dumps(curves, indent=1) + chr(10))
    return 0


def record_nll(x, pr, beta, mask=None):
    u = float(beta) * (x[pr["ib"]] - x[pr["ia"]])
    loss = np.logaddexp(0.0, u) - pr["y"].astype(np.float64) * u
    if mask is None:
        mask = np.ones_like(loss, dtype=bool)
    w = pr["w"][mask].astype(np.float64)
    return float((w * loss[mask]).sum() / max(1e-12, w.sum()))


def group_swap_perm(k, rng):
    """Permute 60 s groups (pairs of adjacent internal 30 s blocks)."""
    perm = np.arange(k, dtype=np.int64)
    internal = list(range(1, k - 1))
    ng = len(internal) // 2
    groups = [internal[2 * g:2 * g + 2] for g in range(ng)]
    order = rng.permutation(ng)
    flat = [i for g in order for i in groups[g]]
    flat += internal[2 * ng:]
    perm[1:k - 1] = np.asarray(flat, np.int64)
    return perm


def run_diagnostics(args, canonical, pairs):
    device = torch.device(args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stores = {}
    sBs = {}
    for split in ("val", "test"):
        st = BlockStore(Path(args.blocks_dir) / ("blocks_%s.npz" % split),
                        order=True, device=device)
        assert_chart_ids(st, canonical[split], split)
        sc = pd.read_parquet(Path(args.bscores_dir) / ("b_scores_%s.parquet" % split))
        sc = sc.set_index("beatmap_id")["x"].reindex(canonical[split])
        stores[split] = st
        sBs[split] = sc.to_numpy(np.float64)
    st = stores["test"]
    eligible = st.eligible_internal_full(kmin=6)
    elig = np.flatnonzero(eligible)
    pr = pairs["test"]
    pair_mask = eligible[pr["ia"]] & eligible[pr["ib"]]
    log("test charts=%d eligible=%d pairs=%d eligible_pairs=%d"
        % (st.n_charts, elig.size, pr["n_pairs"], int(pair_mask.sum())))
    sample = elig[np.random.default_rng(0).permutation(elig.size)[: min(120, elig.size)]]
    report = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "test_charts": int(st.n_charts), "eligible_charts": int(elig.size),
              "eligible_pairs": int(pair_mask.sum()),
              "note": "shuffle diagnostics only; permutations are not a null distribution",
              "arms": {}}
    for arm in ("inv", "order"):
        for seed in [int(x) for x in args.seed.split(",")]:
            adir = Path(args.heads_root) / arm / ("s%02d" % seed)
            hp = adir / "head.pt"
            if not hp.exists():
                log("skip missing " + str(hp))
                continue
            model = BlockHead(512, 6, order=(arm == "order"), d=args.d_model,
                              heads=args.heads, ff=args.d_ff, layers=args.layers,
                              dropout=args.dropout, hidden=args.hidden).to(device)
            model.load_state_dict(torch.load(hp, map_location="cpu",
                                             weights_only=False)["state_dict"])
            model.eval()
            xv = score_split(model, stores["val"], sBs["val"])
            beta, _ = eval_pairs(xv, pairs["val"])
            xt = score_split(model, st, sBs["test"])
            nll_full = record_nll(xt, pr, beta)
            nll_sub = record_nll(xt, pr, beta, mask=pair_mask)
            base_res = residual(model, st, sample).cpu().numpy()
            entry = {"beta_val": float(beta), "test_record": float(nll_full),
                     "eligible_record": float(nll_sub), "shuffle": {}, "group_swap": {},
                     "invariance_check": {}}
            for r in range(args.diag_reps):
                rng = np.random.default_rng(1000 + r)
                rp = residual(model, st, elig, permute=True, rng=rng).cpu().numpy()
                xp = xt.copy()
                xp[elig] = sBs["test"][elig] + rp
                d = rp - residual(model, st, elig).cpu().numpy()
                entry["shuffle"]["rep%d" % r] = {
                    "record": record_nll(xp, pr, beta),
                    "delta": record_nll(xp, pr, beta) - nll_full,
                    "eligible_delta": record_nll(xp, pr, beta, mask=pair_mask) - nll_sub,
                    "mean_abs_residual_change": float(np.abs(d).mean()),
                }
                rng = np.random.default_rng(2000 + r)
                rq = residual(model, st, elig, rng=rng, perm_fn=group_swap_perm).cpu().numpy()
                xq = xt.copy()
                xq[elig] = sBs["test"][elig] + rq
                entry["group_swap"]["rep%d" % r] = {
                    "record": record_nll(xq, pr, beta),
                    "delta": record_nll(xq, pr, beta) - nll_full,
                }
            # numeric permutation-invariance check on the sampled charts
            diffs = []
            for r in range(3):
                rng = np.random.default_rng(3000 + r)
                rp = residual(model, st, sample, permute=True, rng=rng).cpu().numpy()
                diffs.append(np.abs(rp - base_res))
            entry["invariance_check"] = {
                "n_charts": int(sample.size),
                "max_abs_delta": float(np.max(np.concatenate(diffs))),
                "mean_abs_delta": float(np.mean(np.concatenate(diffs))),
            }
            report["arms"]["%s/s%02d" % (arm, seed)] = entry
            log("%s seed=%d test=%.6f shuffle_delta=%s group_delta=%s inv_max=%.2e"
                % (arm, seed, nll_full,
                   [round(v["delta"], 6) for v in entry["shuffle"].values()],
                   [round(v["delta"], 6) for v in entry["group_swap"].values()],
                   entry["invariance_check"]["max_abs_delta"]))
    (out / "diagnostics.json").write_text(json.dumps(report, indent=1) + chr(10))
    return 0


def main():
    ap = argparse.ArgumentParser(description="E3 order-head training / positive control / diagnostics")
    ap.add_argument("--mode", choices=["real", "positive_control", "diagnostics"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--emb-dir", type=Path, default=Path("results/e3_e4/emb"))
    ap.add_argument("--blocks-dir", type=Path, default=Path("results/e3_e4/blocks"))
    ap.add_argument("--bscores-dir", type=Path, default=Path("results/e3_e4/b_scores"))
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--heads-root", type=Path, default=None)
    ap.add_argument("--arms", default="inv,order")
    ap.add_argument("--seed", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--pc-k", type=int, default=8)
    ap.add_argument("--diag-reps", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.mode == "positive_control":
        return run_positive_control(args)
    canonical = load_canonical(Path(args.emb_dir))
    pairs = build_pairs(Path(args.split_table), canonical, seed=0)
    if args.mode == "diagnostics":
        if args.heads_root is None:
            args.heads_root = args.out_dir
        return run_diagnostics(args, canonical, pairs)
    return run_real(args, canonical, pairs)


if __name__ == "__main__":
    raise SystemExit(main())