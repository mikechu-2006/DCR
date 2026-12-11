#!/usr/bin/env python3
"""Uncapped (val/test) DCR readout: add windows beyond the 24-window prefix.

Uses the existing 5 random-init ChartHead p=2 heads.  Train cache stays capped;
only val/test get the extra windows.  Reports base, metadata_only and ext5
stacks for both capped and uncapped, plus the per-seed ext5 spread.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

from master_table_fixed180 import bt_stack, metrics_for, pairs  # noqa: E402
from step2_chart_encoder import ChartHead  # noqa: E402

SPLIT = "data/processed/step1_h4c_fixed180_a995_split.parquet"
SIGNALS = "data/processed/rank_signals_1k.parquet"
META = "data/processed/beatmap_meta_full.csv"
BASE = ".tmp_shared/f180/d300k_bld"
SEED_ROOT = "results/unified/fixed180_a995_s1/d300k_lp/seed_sweep"
OUT_DIR = "results/unified/fixed180_a995_s1/master_table"


def load_npz(path):
    z = np.load(path)
    return z["u"].astype(np.float32), z["p"].astype(np.float32), z["ptr"].astype(np.int64), z["chart_ids"].astype(np.int64)


def head_scores(head, u):
    with torch.no_grad():
        return head(torch.from_numpy(u)).clamp_min(0.0).numpy().astype(np.float64)


def pooled(s, p):
    keep = p > 0
    s, p = s[keep], p[keep]
    if p.sum() <= 0:
        return 1e-6
    return max(1e-6, float(np.sqrt((p * s ** 2).sum() / p.sum())))


def score_windows(split, heads):
    u, p, ptr, ids = load_npz(REPO / BASE / f"win_{split}.npz")
    pos = {int(b): k for k, b in enumerate(ids)}
    capped = []
    for head in heads:
        scores = head_scores(head, u)
        capped.append(np.array([pooled(scores[a:b], p[a:b]) for a, b in zip(ptr[:-1], ptr[1:])]))

    extra_path = REPO / OUT_DIR / f"extra_{split}.npz"
    uncapped = [scores.copy() for scores in capped]
    if not extra_path.exists():
        print(f"[uncap] {split}: no extra file", flush=True)
        return ids, capped, uncapped

    eu, ep, eptr, eids = load_npz(extra_path)
    for head, chart_scores in zip(heads, uncapped):
        extra_scores = head_scores(head, eu)
        for b, a_extra, b_extra in zip(eids, eptr[:-1], eptr[1:]):
            c = pos[int(b)]
            a, z = ptr[c:c + 2]
            weights = np.concatenate([p[a:z], ep[a_extra:b_extra]])
            scores = np.concatenate([head_scores(head, u[a:z]), extra_scores[a_extra:b_extra]])
            chart_scores[c] = pooled(scores, weights)
    change = np.abs(np.mean(uncapped, axis=0) - np.mean(capped, axis=0))
    print(f"[uncap] {split}: extra charts={len(eids)} windows={int(eptr[-1])} "
          f"mean|dD| all={change.mean():.4f} extra={change[[pos[int(b)] for b in eids]].mean():.4f}", flush=True)
    return ids, capped, uncapped


def load_heads():
    heads = []
    for d in sorted((REPO / SEED_ROOT).glob("random_s*")):
        ck = torch.load(d / "head_p2.pt", map_location="cpu", weights_only=False)
        head = ChartHead(512, 256, 0.1)
        head.load_state_dict(ck["head"])
        heads.append(head.eval())
    return heads


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=f"{OUT_DIR}/uncapped_valtest.csv")
    args = ap.parse_args()
    out_csv = REPO / args.out

    sp = pd.read_parquet(REPO / SPLIT)
    sp["beatmap_id"] = sp.beatmap_id.astype(np.int64)
    sp["loss"] = sp.loss.astype(np.float64)
    sig = pd.read_parquet(REPO / SIGNALS).drop_duplicates("beatmap_id").set_index("beatmap_id")
    meta = pd.read_csv(REPO / META, usecols=["beatmap_id", "hit_length"]).drop_duplicates("beatmap_id").set_index("beatmap_id")

    heads = load_heads()
    print(f"[uncap] {len(heads)} heads", flush=True)

    data = {}
    for split in ("val", "test"):
        ids, cap_seed, unc_seed = score_windows(split, heads)
        data[split] = dict(ids=ids, cap=cap_seed, unc=unc_seed)

    # pairs / features
    vids = data["val"]["ids"]; tids = data["test"]["ids"]
    pos_v = {int(b): k for k, b in enumerate(vids)}; pos_t = {int(b): k for k, b in enumerate(tids)}
    vr = sp[(sp.split == "val") & sp.beatmap_id.isin(pos_v)]
    tr = sp[(sp.split == "test") & sp.beatmap_id.isin(pos_t)]
    val = pairs(vr, pos_v); val["rows"] = vr
    test = pairs(tr, pos_t); test["rows"] = tr

    def feats(ids):
        return pd.DataFrame({
            "msd": [float(sig.msd_overall.get(i, np.nan)) for i in ids],
            "sunny": [float(sig.sunny_star.get(i, np.nan)) for i in ids],
            "log_n": np.log1p([float(sig.n_notes.get(i, np.nan)) for i in ids]),
            "od": [float(sig.od.get(i, np.nan)) for i in ids],
            "log_len": np.log([float(meta.hit_length.get(i, np.nan)) for i in ids]),
        })
    Fv, Ft = feats(vids), feats(tids)

    def stack_m(dv, dt, cols):
        Xv = Fv[cols].copy(); Xv.insert(0, "D", dv)
        Xt = Ft[cols].copy(); Xt.insert(0, "D", dt)
        rw = val["pn"] / (val["pn"] * (val["pn"] - 1) / 2.0)
        s_v, s_t, _ = bt_stack(Xv.to_numpy(), Xt.to_numpy(), val["y"], val["ia"], val["ib"], rw)
        return metrics_for(s_v, s_t, val, test, len(tids), pos_t)

    rows = []
    for tag, key in (("capped", "cap"), ("uncapped", "unc")):
        dv = np.mean(data["val"][key], axis=0); dt = np.mean(data["test"][key], axis=0)
        specs = (("base", []), ("metadata_only", ["od", "log_len"]),
                 ("ext5", ["msd", "sunny", "log_n", "od", "log_len"]))
        for variant, cols in specs:
            m = metrics_for(dv, dt, val, test, len(tids), pos_t) if not cols else stack_m(dv, dt, cols)
            rows.append({"tag": tag, "variant": variant, "record": m["record"], "pair": m["pair"],
                         "macro": m["macro"], "chart": m["chart"], "beta": m["beta_record"],
                         "spearman_lw": m["spearman_lw"], "spearman_macro": m["spearman_macro"],
                         "spearman_chart": m["spearman_chart"], "acc_pair": m["sign_acc"],
                         "acc_record": m["acc_record"], "acc_macro": m["acc_macro"],
                         "acc_chart": m["acc_chart"]})
            print(f"[{tag} {variant}] record={m['record']:.6f} acc_rec={m['acc_record']:.6f} "
                  f"lw={m['spearman_lw']:.4f}", flush=True)
        # per-seed ext5 spread
        per = []
        for sv, st in zip(data["val"][key], data["test"][key]):
            m = stack_m(sv, st, ["msd", "sunny", "log_n", "od", "log_len"])
            per.append(m["record"])
        print(f"[{tag} ext5 per-seed] mean={np.mean(per):.6f} sd={np.std(per, ddof=1):.6f} "
              f"range={max(per)-min(per):.6f}", flush=True)
        rows.append({"tag": tag, "variant": "ext5_seed_mean", "record": float(np.mean(per)),
                     "pair": float("nan"), "macro": float("nan"), "chart": float("nan"),
                     "beta": float("nan"), "spearman_lw": float("nan"),
                     "spearman_macro": float("nan"), "spearman_chart": float("nan"),
                     "acc_pair": float("nan"), "acc_record": float("nan"),
                     "acc_macro": float("nan"), "acc_chart": float("nan")})

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(df.round(6).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
