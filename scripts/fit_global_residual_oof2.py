#!/usr/bin/env python3
"""Robustness checks for D1-on-B.

(a) 10 chart folds instead of 5: each fold model trains on ~81% of pairs, closer
    to the full B, so the OOF residual is less dominated by fold-model error.
(b) transfer test: fit the global residual on seed-0 *in-sample* train scores,
    then apply the same w_g to seed-1 / seed-2 / ensemble scores.  A real chart
    level global signal should transfer across seeds; seed-0-specific noise
    should not.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from fit_core_readout import fit_beta, metrics, pair_arrays  # noqa: E402

spec = importlib.util.spec_from_file_location("fra", str(ROOT / "scripts/fit_readout_arms.py"))
fra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fra)


def log(m):
    print(f"[d1b2] {m}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--arms-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--lam-grid", default="1e-4,1e-3,1e-2")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    lams = [float(x) for x in args.lam_grid.split(",") if x.strip()]

    w_a = np.load(args.arms_dir / "A" / "w.npy").astype(np.float64)
    df = pd.read_parquet(args.split_table)
    D = {}
    for split in ("train", "val", "test"):
        z = np.load(args.emb_dir / f"emb_{split}.npz")
        ids = z["ids"].astype(np.int64)
        cmap = {int(b): i for i, b in enumerate(ids)}
        sub = df[df.split == split]
        sub = sub[sub.beatmap_id.astype(int).isin(cmap)].reset_index(drop=True)
        ia, ib, y, w, pp = pair_arrays(sub, cmap, args.max_pairs if split == "train" else 0, 0)
        D[split] = dict(ids=ids, cmap=cmap, sub=sub, ia=ia, ib=ib, y=y, w=w, pp=pp,
                        Z=fra.whiten(z["z"].astype(np.float64)),
                        G=fra.whiten(z["zg"].astype(np.float64)),
                        M=fra.whiten(z["zmean"].astype(np.float64)))
    used = np.asarray([D["train"]["cmap"][int(b)] for b in D["train"]["sub"].beatmap_id.unique()])
    for key in ("Z", "G", "M"):
        mu, sd = fra.stats_fit(D["train"][key], used)
        for s in D:
            D[s][key] = (D[s][key] - mu) / sd
    tr, va, te = D["train"], D["val"], D["test"]
    base_a = {s: D[s]["Z"] @ w_a for s in D}

    def arm_scores(arm, split):
        p = args.arms_dir / arm / f"scores_{split}.parquet"
        return pd.read_parquet(p).set_index("beatmap_id")["x"].reindex(D[split]["ids"]).to_numpy(np.float64)

    B = {s: arm_scores("B/s00", s) for s in ("train", "val", "test")}
    Bens = {s: arm_scores("B/ensemble", s) for s in ("val", "test")}
    B1 = {s: arm_scores("B/s01", s) for s in ("val", "test")}
    B2 = {s: arm_scores("B/s02", s) for s in ("val", "test")}

    ns = argparse.Namespace(device="cpu", hidden=128, lr=1e-3, wd=1e-4, epochs=args.epochs,
                            batch_pairs=8192, patience=args.patience)
    n_charts = len(tr["ids"])
    rows_per_chart = tr["sub"].groupby("beatmap_id").size()
    order = np.argsort(-np.asarray([rows_per_chart.get(int(b), 0) for b in tr["ids"]]))
    folds = np.empty(n_charts, np.int64)
    folds[order] = np.arange(n_charts) % args.folds
    va_dict = dict(z=va["Z"], ia=va["ia"], ib=va["ib"], y=va["y"], w=va["w"], pp=va["pp"])
    oof = np.full(n_charts, np.nan)
    for k in range(args.folds):
        keep = (folds[tr["ia"]] != k) & (folds[tr["ib"]] != k)
        trk = dict(z=tr["Z"], ia=tr["ia"][keep], ib=tr["ib"][keep], y=tr["y"][keep],
                   w=tr["w"][keep], pp=tr["pp"][keep])
        head, best = fra.train_residual_mlp2(trk, va_dict, w_a, base_a["train"], base_a["val"], ns, 0)
        with torch.no_grad():
            f_all = head(torch.as_tensor(tr["Z"], dtype=torch.float32)).squeeze(-1).numpy()
        mk = folds == k
        oof[mk] = base_a["train"][mk] + f_all[mk]
        log(f"fold {k}: pairs={int(keep.sum())} best_ep={best['ep'] + 1} val={best['rec']:.6f}")
    assert np.isfinite(oof).all()

    def fit_wg(base_tr, Gtr, base_val, Gval):
        best = None
        for lam in lams:
            wg, _ = fra.fit_bt(Gtr, tr["ia"], tr["ib"], tr["y"], tr["w"], lam,
                               base=base_tr, init=np.zeros(Gtr.shape[1]), maxiter=200)
            xv = base_val + Gval @ wg
            beta, _ = fit_beta(xv, va["ia"], va["ib"], va["y"], va["w"])
            mv = metrics(xv, va["ia"], va["ib"], va["y"], va["w"], va["pp"], beta)
            if best is None or mv["record"] < best[0]["record"]:
                best = (mv, wg.copy(), beta, lam)
        return best

    res = {"folds": args.folds}
    for tag, key in (("oof10_zg", "G"), ("oof10_zmean", "M")):
        mv, wg, beta, lam = fit_wg(oof, tr[key], B["val"], va[key])
        r = {"lam": lam, "beta": beta, "w_g_norm": float(np.linalg.norm(wg)), "val": mv}
        for name, base in (("test", B["test"]), ("test_ens", Bens["test"])):
            x = base + te[key] @ wg
            r[name] = metrics(x, te["ia"], te["ib"], te["y"], te["w"], te["pp"], beta)
            pd.DataFrame({"beatmap_id": te["ids"], "x": x}).to_parquet(out / f"{tag}_{name}.parquet", index=False)
        pd.DataFrame({"beatmap_id": va["ids"], "x": B["val"] + va[key] @ wg}).to_parquet(
            out / f"{tag}_val.parquet", index=False)
        log(f"{tag}: lam={lam:g} |wg|={np.linalg.norm(wg):.3f} test={r['test']['record']:.6f} "
            f"test_ens={r['test_ens']['record']:.6f}")
        res[tag] = r

    # transfer: in-sample seed-0 w_g applied to other seed bases
    mv, wg_in, beta0, lam0 = fit_wg(B["train"], tr["G"], B["val"], va["G"])
    res["insample_fit"] = {"lam": lam0, "beta": beta0, "w_g_norm": float(np.linalg.norm(wg_in)), "val": mv}
    log(f"insample w_g: lam={lam0:g} |wg|={np.linalg.norm(wg_in):.3f}")
    for tag, bv, bt in (("s00", B["val"], B["test"]), ("s01", B1["val"], B1["test"]),
                        ("s02", B2["val"], B2["test"]), ("ens", Bens["val"], Bens["test"])):
        xv = bv + va["G"] @ wg_in
        beta, _ = fit_beta(xv, va["ia"], va["ib"], va["y"], va["w"])
        mt = metrics(bt + te["G"] @ wg_in, te["ia"], te["ib"], te["y"], te["w"], te["pp"], beta)
        m0 = metrics(bt, te["ia"], te["ib"], te["y"], te["w"], te["pp"], fit_beta(bt, te["ia"], te["ib"], te["y"], te["w"])[0])
        res[f"transfer_{tag}"] = {"beta": beta, "test": mt, "base_own_beta": m0}
        log(f"transfer->{tag}: test={mt['record']:.6f} (base {m0['record']:.6f})")
        pd.DataFrame({"beatmap_id": te["ids"], "x": bt + te["G"] @ wg_in}).to_parquet(
            out / f"transfer_{tag}_test.parquet", index=False)
        pd.DataFrame({"beatmap_id": va["ids"], "x": xv}).to_parquet(out / f"transfer_{tag}_val.parquet", index=False)
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    log(f"DONE elapsed={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
