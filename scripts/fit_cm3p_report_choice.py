#!/usr/bin/env python3
"""CM3P readout choice for the report: linear vs multi-seed MLP ensemble.

Protocol on fixed180_a995:
  * content = legacy chart_content_cm3p_local.parquet (512-d), z-scored on train
  * fit on fixed180 train comparisons (2M uniform sample): linear BT and a
    residual MLP (seeds 0..4); MLP ensemble = mean of the per-seed chart scores
  * choose the readout on VAL record NLL (test never used for selection)
  * report the chosen readout with two val-fitted post-hoc stacks:
        metadata_only = [D, OD, log_length]
        ext5          = [D, msd, sunny, log_n, OD, log_length]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from master_table_fixed180 import bt_stack, metrics_for  # noqa: E402
from fit_cm3p_fixed180_mlp import (  # noqa: E402
    build_pairs, fit_beta, fit_linear, fit_mlp, rec_weights,
)

SPLIT = "data/processed/step1_h4c_fixed180_a995_split.parquet"
CONTENT = "data/processed/chart_content_cm3p_local.parquet"
SIGNALS = "data/processed/rank_signals_1k.parquet"
META = "data/processed/beatmap_meta_full.csv"


def record_nll(d, val):
    b = fit_beta(d, val["ia"], val["ib"], val["y"], rec_weights(val["pn"]))
    z = b * (d[val["ib"]] - d[val["ia"]])
    loss = np.logaddexp(0.0, z) - val["y"] * z
    w = rec_weights(val["pn"])
    return float((w * loss).sum() / w.sum()), b


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--cap", type=int, default=2_000_000)
    ap.add_argument("--split", type=Path, default=REPO / SPLIT)
    ap.add_argument("--content", type=Path, default=REPO / CONTENT)
    ap.add_argument("--signals", type=Path, default=REPO / SIGNALS)
    ap.add_argument("--meta", type=Path, default=REPO / META)
    ap.add_argument("--out-dir", default="results/unified/fixed180_a995_s1/master_table")
    args = ap.parse_args()
    out = REPO / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    sp = pd.read_parquet(args.split)
    sp["beatmap_id"] = sp.beatmap_id.astype(np.int64)
    sp["loss"] = sp.loss.astype(np.float64)
    content = pd.read_parquet(args.content).set_index("beatmap_id")
    sig = pd.read_parquet(args.signals).drop_duplicates("beatmap_id").set_index("beatmap_id")
    meta = pd.read_csv(args.meta, usecols=["beatmap_id", "hit_length"]) \
        .drop_duplicates("beatmap_id").set_index("beatmap_id")

    ids = sorted(set(sp.beatmap_id) & set(content.index) & set(sig.index) & set(meta.index))
    pos = {int(b): k for k, b in enumerate(ids)}
    C = np.stack([content.embedding.loc[i] for i in ids]).astype(np.float64)
    C = (C - C.mean(0)) / (C.std(0) + 1e-9)
    print(f"[data] charts={len(ids)}", flush=True)

    tr = sp[(sp.split == "train") & sp.beatmap_id.isin(pos)]
    va = sp[(sp.split == "val") & sp.beatmap_id.isin(pos)]
    te = sp[(sp.split == "test") & sp.beatmap_id.isin(pos)]
    ia, ib, yy, pn = build_pairs(tr, pos, cap=args.cap)

    val_ids = sorted(set(va.beatmap_id)); pos_v = {int(b): k for k, b in enumerate(val_ids)}
    test_ids = sorted(set(te.beatmap_id)); pos_t = {int(b): k for k, b in enumerate(test_ids)}
    val = dict(rows=va); test = dict(rows=te)
    val["ia"], val["ib"], val["y"], val["pn"] = build_pairs(va, pos_v)
    test["ia"], test["ib"], test["y"], test["pn"] = build_pairs(te, pos_t)
    val["n_players"] = va.player_id.nunique(); test["n_players"] = te.player_id.nunique()
    val_g = dict()
    val_g["ia"], val_g["ib"], val_g["y"], val_g["pn"] = build_pairs(va, pos)
    print(f"[pairs] train={len(ia)} val={len(val['ia'])} test={len(test['ia'])}", flush=True)

    def feat(part_ids):
        return pd.DataFrame({
            "msd": [float(sig.msd_overall.get(i, np.nan)) for i in part_ids],
            "sunny": [float(sig.sunny_star.get(i, np.nan)) for i in part_ids],
            "log_n": np.log1p([float(sig.n_notes.get(i, np.nan)) for i in part_ids]),
            "od": [float(sig.od.get(i, np.nan)) for i in part_ids],
            "log_len": np.log([float(meta.hit_length.get(i, np.nan)) for i in part_ids]),
        })
    Fv, Ft = feat(val_ids), feat(test_ids)

    w_lin = fit_linear(C, ia, ib, yy)
    d_lin = C @ w_lin
    print("[readout] linear fitted", flush=True)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    ds = []
    for seed in seeds:
        d, vn, step = fit_mlp(C, ia, ib, yy, w_lin, val_g, seed)
        ds.append(d)
        print(f"[readout] mlp s{seed} val={vn:.6f} step={step}", flush=True)
    d_ens = np.mean(ds, axis=0)
    pd.DataFrame({"beatmap_id": ids, "d_linear": d_lin,
                  **{f"d_mlp_s{s}": x for s, x in zip(seeds, ds)},
                  "d_mlp_ens": d_ens}).to_parquet(out / "cm3p_scores_sweep.parquet", index=False)

    def stack_scores(d, cols):
        dv = d[[pos[int(b)] for b in val_ids]]
        dt = d[[pos[int(b)] for b in test_ids]]
        if not cols:
            return dv, dt
        Xv = Fv[cols].copy(); Xv.insert(0, "D", dv)
        Xt = Ft[cols].copy(); Xt.insert(0, "D", dt)
        return bt_stack(Xv.to_numpy(), Xt.to_numpy(), val["y"], val["ia"], val["ib"],
                        rec_weights(val["pn"]))[:2]

    rows = []
    variants = (("base", []), ("metadata_only", ["od", "log_len"]),
                ("ext5", ["msd", "sunny", "log_n", "od", "log_len"]))
    for name, d in (("cm3p_linear", d_lin), ("cm3p_mlp_ens", d_ens)):
        for variant, cols in variants:
            s_v, s_t = stack_scores(d, cols)
            mm = metrics_for(s_v, s_t, val, test, len(test_ids), pos_t)
            vn, _ = record_nll(s_v, val)
            rows.append({"readout": name, "variant": variant, "val_record": vn,
                         "test_record": mm["record"], "test_pair": mm["pair"],
                         "test_macro": mm["macro"], "test_chart": mm["chart"],
                         "beta": mm["beta_record"], "spearman_lw": mm["spearman_lw"],
                         "spearman_macro": mm["spearman_macro"],
                         "spearman_chart": mm["spearman_chart"],
                         "sign_acc": mm["sign_acc"]})
            print(f"[{name} {variant}] val={vn:.6f} test={mm['record']:.6f} "
                  f"lw={mm['spearman_lw']:.4f} sign={mm['sign_acc']:.4f}", flush=True)

    # per-seed ext5 spread for the MLP readout
    per_seed = []
    for seed, d in zip(seeds, ds):
        s_v, s_t = stack_scores(d, ["msd", "sunny", "log_n", "od", "log_len"])
        mm = metrics_for(s_v, s_t, val, test, len(test_ids), pos_t)
        per_seed.append(mm["record"])
        print(f"[mlp s{seed} ext5] test={mm['record']:.6f}", flush=True)
    print(f"[mlp ext5 per-seed] mean={np.mean(per_seed):.6f} "
          f"sd={np.std(per_seed, ddof=1):.6f} range={max(per_seed)-min(per_seed):.6f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "cm3p_readout_choice.csv", index=False)
    print(df.round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
