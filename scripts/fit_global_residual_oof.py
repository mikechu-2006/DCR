#!/usr/bin/env python3
"""Does the global residual (D1) add anything on top of the nonlinear mean (B)?

B is frozen; a linear global residual w_g^T z_g is fitted on *cross-fitted* train
scores, so every chart's base score comes from a model that never saw it:

  * 5 chart folds over the train charts, balanced by train row count
  * for fold k, train the same B recipe on pairs with neither chart in fold k
  * fold-k charts get their base score from that model (out of sample)
  * w_g is fitted on pooled OOF train pairs with the record-weighted BT loss
  * lambda picked on val (base = full B), beta on val, test evaluated once

Controls reuse the OOF base: shuffled z_g, random Gaussian, zmean, and an OOF-A
run (D1 vs A) to check the original D1 gain survives cross-fitting.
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
    print(f"[d1b] {m}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--split-table", type=Path,
                    default=ROOT / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--arms-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lam-grid", default="1e-4,1e-3,1e-2")
    ap.add_argument("--max-pairs", type=int, default=2_000_000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-pairs", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    lams = [float(x) for x in args.lam_grid.split(",") if x.strip()]

    w_a = np.load(args.arms_dir / "A" / "w.npy").astype(np.float64)
    stats = np.load(args.arms_dir / "feature_stats.npz")
    df = pd.read_parquet(args.split_table)

    D = {}
    for split in ("train", "val", "test"):
        z = np.load(args.emb_dir / f"emb_{split}.npz")
        ids = z["ids"].astype(np.int64)
        cmap = {int(b): i for i, b in enumerate(ids)}
        sub = df[df.split == split]
        sub = sub[sub.beatmap_id.astype(int).isin(cmap)].reset_index(drop=True)
        ia, ib, y, w, pp = pair_arrays(sub, cmap, args.max_pairs if split == "train" else 0, args.seed)
        D[split] = dict(ids=ids, cmap=cmap, sub=sub, ia=ia, ib=ib, y=y, w=w, pp=pp,
                        Z=fra.whiten(z["z"].astype(np.float64)),
                        G=fra.whiten(z["zg"].astype(np.float64)),
                        M=fra.whiten(z["zmean"].astype(np.float64)))
        log(f"{split}: charts={len(ids)} pairs={len(y)}")

    used = np.asarray([D["train"]["cmap"][int(b)] for b in D["train"]["sub"].beatmap_id.unique()])
    mz, sz = fra.stats_fit(D["train"]["Z"], used)
    mg, sg = fra.stats_fit(D["train"]["G"], used)
    mm, sm = fra.stats_fit(D["train"]["M"], used)
    for s in D:
        D[s]["Z"] = (D[s]["Z"] - mz) / sz
        D[s]["G"] = (D[s]["G"] - mg) / sg
        D[s]["M"] = (D[s]["M"] - mm) / sm

    tr, va, te = D["train"], D["val"], D["test"]
    base_a = {s: D[s]["Z"] @ w_a for s in D}
    n_charts = len(tr["ids"])
    log(f"train charts={n_charts} pairs={len(tr['y'])}")

    def arm_scores(arm, split):
        p = args.arms_dir / arm / f"scores_{split}.parquet"
        return pd.read_parquet(p).set_index("beatmap_id")["x"].reindex(D[split]["ids"]).to_numpy(np.float64)

    A_val, A_test = arm_scores("A", "val"), arm_scores("A", "test")
    B_val, B_test = arm_scores("B/s00", "val"), arm_scores("B/s00", "test")
    Bens_val, Bens_test = arm_scores("B/ensemble", "val"), arm_scores("B/ensemble", "test")
    B_train = arm_scores("B/s00", "train")

    rows_per_chart = tr["sub"].groupby("beatmap_id").size()
    order = np.argsort(-np.asarray([rows_per_chart.get(int(b), 0) for b in tr["ids"]]))
    folds = np.empty(n_charts, np.int64)
    folds[order] = np.arange(n_charts) % args.folds

    va_dict = dict(z=va["Z"], ia=va["ia"], ib=va["ib"], y=va["y"], w=va["w"], pp=va["pp"])
    ns = argparse.Namespace(device="cpu", hidden=args.hidden, lr=args.lr, wd=args.wd,
                            epochs=args.epochs, batch_pairs=args.batch_pairs,
                            patience=args.patience)
    oof_b = np.full(n_charts, np.nan)
    oof_a = np.full(n_charts, np.nan)
    fold_info = []
    for k in range(args.folds):
        t1 = time.time()
        keep = (folds[tr["ia"]] != k) & (folds[tr["ib"]] != k)
        trk = dict(z=tr["Z"], ia=tr["ia"][keep], ib=tr["ib"][keep], y=tr["y"][keep],
                   w=tr["w"][keep], pp=tr["pp"][keep])
        head, best = fra.train_residual_mlp2(trk, va_dict, w_a, base_a["train"], base_a["val"], ns, args.seed)
        with torch.no_grad():
            f_all = head(torch.as_tensor(tr["Z"], dtype=torch.float32)).squeeze(-1).numpy()
        mk = folds == k
        oof_b[mk] = base_a["train"][mk] + f_all[mk]
        w_k, _ = fra.fit_bt(tr["Z"], trk["ia"], trk["ib"], trk["y"], trk["w"], 1e-3, maxiter=100)
        oof_a[mk] = (tr["Z"] @ w_k)[mk]
        fold_info.append({"fold": k, "train_pairs": int(keep.sum()), "best_ep": best["ep"] + 1,
                          "val": float(best["rec"]), "sec": round(time.time() - t1, 1)})
        log(f"fold {k}: pairs={int(keep.sum())} best_ep={best['ep'] + 1} val={best['rec']:.6f} sec={time.time() - t1:.0f}")

    assert np.isfinite(oof_b).all() and np.isfinite(oof_a).all()

    def fit_eval(base_tr, Gtr, Gval, Gtest, tag, base_val, base_test, base_test_ens=None):
        best = None
        for lam in lams:
            wg, fl = fra.fit_bt(Gtr, tr["ia"], tr["ib"], tr["y"], tr["w"], lam,
                                base=base_tr, init=np.zeros(Gtr.shape[1]), maxiter=200)
            xv = base_val + Gval @ wg
            beta, _ = fit_beta(xv, va["ia"], va["ib"], va["y"], va["w"])
            mv = metrics(xv, va["ia"], va["ib"], va["y"], va["w"], va["pp"], beta)
            if best is None or mv["record"] < best[0]["val"]["record"]:
                best = ({"lam": lam, "val": mv, "fit_loss": fl}, wg.copy(), beta)
        rec, wg, beta = best
        res = {"tag": tag, "lam": rec["lam"], "w_g_norm": float(np.linalg.norm(wg)),
               "beta": beta, "val": rec["val"]}
        for name, base in (("test", base_test), ("test_ens", base_test_ens)):
            if base is None:
                continue
            x = base + Gtest @ wg
            res[name] = metrics(x, te["ia"], te["ib"], te["y"], te["w"], te["pp"], beta)
            pd.DataFrame({"beatmap_id": te["ids"], "x": x}).to_parquet(out / f"{tag}_{name}.parquet", index=False)
        xv = base_val + Gval @ wg
        pd.DataFrame({"beatmap_id": va["ids"], "x": xv}).to_parquet(out / f"{tag}_val.parquet", index=False)
        log(f"{tag}: lam={rec['lam']:g} |wg|={np.linalg.norm(wg):.3f} val={rec['val']['record']:.6f} " +
            " ".join(f"{k}={res[k]['record']:.6f}" for k in ("test", "test_ens") if k in res))
        return res

    rng = np.random.default_rng(args.seed)
    G_shuf = {s: D[s]["G"][rng.permutation(len(D[s]["G"]))] for s in D}
    G_rand = {s: rng.normal(size=D[s]["G"].shape) for s in D}

    results = {"folds": fold_info}
    variants = [
        ("d1b_zg", D["train"]["G"], D["val"]["G"], D["test"]["G"]),
        ("d1b_shuf", G_shuf["train"], G_shuf["val"], G_shuf["test"]),
        ("d1b_rand", G_rand["train"], G_rand["val"], G_rand["test"]),
        ("d1b_zmean", D["train"]["M"], D["val"]["M"], D["test"]["M"]),
    ]
    for tag, gtr, gv, gt in variants:
        results[tag] = fit_eval(oof_b, gtr, gv, gt, tag, B_val, B_test, Bens_test)
    results["d1b_insample"] = fit_eval(B_train, D["train"]["G"], D["val"]["G"], D["test"]["G"],
                                       "d1b_insample", B_val, B_test, Bens_test)
    results["d1a_oof"] = fit_eval(oof_a, D["train"]["G"], D["val"]["G"], D["test"]["G"],
                                  "d1a_oof", A_val, A_test)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    log(f"DONE elapsed={time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
