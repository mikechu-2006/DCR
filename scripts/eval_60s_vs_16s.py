#!/usr/bin/env python3
"""Paired 60 s vs 16 s DCR readout evaluation.

Both arms use the identical protocol: 5 random-init ChartHead p=2, per-window
scores pooled with note-count weights (p=2), per-chart d = mean over the 5 heads,
ext5 BT stack (D, msd_overall, sunny_star, log1p(n_notes), OD, log(hit_length))
fitted on val and frozen for test.  Train readout is unchanged (16 s train cap 24;
60 s train cap 7 per the plan); val/test are uncapped in both arms.

16 s arm : archived prefix-24 window caches (.tmp_shared/f180/d300k_bld) plus the
           extra val/test windows (master_table/extra_{val,test}.npz) and the 5
           archived random-init heads.
60 s arm : results/fixed180_60s/win60 (uncapped val/test) and 5 locally refit heads.

Primary: test record NLL of ext5 (5-head ensemble).  Paired delta is 60s - 16s on
the same test pairs with an account x mapset two-way cluster bootstrap (600 reps,
seed 20261201) and a player-cluster sensitivity (2,000 reps).

--check16 runs only the 16 s arm; pass --expect-ext5/--expect-d to turn it into
the G0 reproduction gate.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "data2vec_main"))

from master_table_fixed180 import bt_stack, fit_beta, metrics_for, pairs, weights  # noqa: E402
from step2_chart_encoder import ChartHead  # noqa: E402

EXTS = ["msd", "sunny", "log_n", "od", "log_len"]
SIG = "data/processed/rank_signals_1k.parquet"
META = "data/processed/beatmap_meta_full.csv"
SPLIT = "data/processed/step1_h4c_fixed180_a995_split.parquet"
HEAD16 = "results/unified/fixed180_a995_s1/d300k_lp/seed_sweep/random_s*/head_p2.pt"
CACHE16 = ".tmp_shared/f180/d300k_bld"
EXTRA16 = "results/unified/fixed180_a995_s1/master_table"
WIN60 = "results/fixed180_60s/win60"
HEAD60 = "results/fixed180_60s/runs/head_s*/head_p2.pt"


def load_npz(path: Path):
    z = np.load(path)
    return (z["u"].astype(np.float32), z["p"].astype(np.float32),
            z["ptr"].astype(np.int64), z["chart_ids"].astype(np.int64))


def load_heads(paths):
    heads = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        h = ChartHead(512, 256, 0.1)
        h.load_state_dict(ck["head"])
        h.eval()
        heads.append(h)
    return heads


def head_scores(head, u):
    with torch.no_grad():
        return head(torch.from_numpy(u)).clamp_min(0.0).numpy().astype(np.float64)


def pooled(s, p):
    keep = p > 0
    s, p = s[keep], p[keep]
    if p.sum() <= 0:
        return 1e-6
    return max(1e-6, float(np.sqrt((p * s ** 2).sum() / p.sum())))


def per_chart_pooled(s, ptr, p):
    return np.array([pooled(s[ptr[c]:ptr[c + 1]], p[ptr[c]:ptr[c + 1]])
                     for c in range(len(ptr) - 1)])


def arm_16s(head_paths, splits):
    """Per-head per-chart d for the uncapped 16 s baseline."""
    heads = load_heads(head_paths)
    out = {}
    for split in splits:
        u, p, ptr, ids = load_npz(REPO / CACHE16 / ("win_%s.npz" % split))
        nc = len(ids)
        pos = {int(b): k for k, b in enumerate(ids)}
        per_head = [per_chart_pooled(head_scores(h, u), ptr, p) for h in heads]
        extra = REPO / EXTRA16 / ("extra_%s.npz" % split)
        if extra.exists():
            eu, ep, eptr, eids = load_npz(extra)
            epos = {int(b): k for k, b in enumerate(eids)}
            for hi, h in enumerate(heads):
                se = head_scores(h, eu)
                for b, k in epos.items():
                    c = pos[b]
                    ss = np.concatenate([head_scores(h, u[ptr[c]:ptr[c + 1]]),
                                         se[eptr[k]:eptr[k + 1]]])
                    pp = np.concatenate([p[ptr[c]:ptr[c + 1]],
                                         ep[eptr[k]:eptr[k + 1]]])
                    per_head[hi][c] = pooled(ss, pp)
        out[split] = (ids, np.stack(per_head))
    return out


def arm_60s(head_paths, splits):
    heads = load_heads(head_paths)
    out = {}
    for split in splits:
        u, p, ptr, ids = load_npz(REPO / WIN60 / ("win_%s.npz" % split))
        per_head = [per_chart_pooled(head_scores(h, u), ptr, p) for h in heads]
        out[split] = (ids, np.stack(per_head))
    return out


def pair_data(sp, ids, split):
    pos = {int(b): i for i, b in enumerate(ids)}
    rows = sp[(sp.split == split) & sp.beatmap_id.isin(pos)].copy()
    rows["ci"] = np.array([pos[int(b)] for b in rows.beatmap_id], dtype=np.int64)
    val = pairs(rows, pos)
    val["rows"] = rows
    return val, pos


def features(sig, meta, ids):
    return pd.DataFrame({
        "msd": [float(sig.msd_overall.get(i, np.nan)) for i in ids],
        "sunny": [float(sig.sunny_star.get(i, np.nan)) for i in ids],
        "log_n": np.log1p([float(sig.n_notes.get(i, np.nan)) for i in ids]),
        "od": [float(sig.od.get(i, np.nan)) for i in ids],
        "log_len": np.log([float(meta.hit_length.get(i, np.nan)) for i in ids]),
    })


def ext_stack(dv, dt, Fv, Ft, val):
    Xv = Fv[EXTS].copy(); Xv.insert(0, "D", dv)
    Xt = Ft[EXTS].copy(); Xt.insert(0, "D", dt)
    rw = val["pn"] / (val["pn"] * (val["pn"] - 1) / 2.0)
    s_v, s_t, w = bt_stack(Xv.to_numpy(), Xt.to_numpy(), val["y"],
                           val["ia"], val["ib"], rw)
    return s_v, s_t, w


def arm_report(arm, sp, sig, meta):
    ids_v, dv_per = arm["val"]
    ids_t, dt_per = arm["test"]
    dv = dv_per.mean(0); dt = dt_per.mean(0)
    val, _ = pair_data(sp, ids_v, "val")
    test, pos_t = pair_data(sp, ids_t, "test")
    Fv = features(sig, meta, ids_v); Ft = features(sig, meta, ids_t)
    out = {
        "coverage": {"val_charts": int(len(ids_v)), "test_charts": int(len(ids_t)),
                     "val_windows": int(len(dv_per[0])), "heads": int(len(dv_per)),
                     "val_pairs": int(len(val["y"])), "test_pairs": int(len(test["y"])),
                     "val_players": int(val["n_players"]),
                     "test_players": int(test["n_players"])},
        "ids": {"val": ids_v, "test": ids_t},
        "D": {"val": dv, "test": dt},
    }
    m = metrics_for(dv, dt, val, test, len(ids_t), pos_t)
    out["D"]["metrics"] = m
    sv, st, w = ext_stack(dv, dt, Fv, Ft, val)
    out["ext5"] = {"val": sv, "test": st, "weights": w}
    out["ext5"]["metrics"] = metrics_for(sv, st, val, test, len(ids_t), pos_t)
    per = []
    for h in range(len(dv_per)):
        sv_h, st_h, _ = ext_stack(dv_per[h], dt_per[h], Fv, Ft, val)
        per.append(metrics_for(sv_h, st_h, val, test, len(ids_t), pos_t)["record"])
    out["ext5_per_head"] = [float(x) for x in per]
    out["val"], out["test"] = val, test
    return out


def dense_cluster_boot(delta, w, cluster, reps, rng):
    _, ci = np.unique(cluster, return_inverse=True)
    P = int(ci.max()) + 1
    sizes = np.bincount(ci, weights=w, minlength=P)
    sums = np.bincount(ci, weights=w * delta, minlength=P)
    out = np.empty(reps)
    for r in range(reps):
        pick = rng.integers(0, P, size=P)
        out[r] = sums[pick].sum() / max(1e-12, sizes[pick].sum())
    return out


def account_mapset_boot(delta, w, acc, m1, m2, reps, seed):
    rng = np.random.default_rng(seed)
    _, ai = np.unique(acc, return_inverse=True)
    _, mi = np.unique(np.r_[m1, m2], return_inverse=True)
    left, right = np.split(mi, 2)
    distinct = left != right
    out = []
    for _ in range(reps):
        aw = rng.poisson(1, size=ai.max() + 1)
        mw = rng.poisson(1, size=mi.max() + 1)
        cnt = aw[ai] * mw[left] * np.where(distinct, mw[right], 1)
        tot = cnt @ w
        if tot:
            out.append(float(cnt @ (w * delta) / tot))
    return [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))]


def pair_loss(s, test, beta):
    z = beta * (s[test["ib"]] - s[test["ia"]])
    return np.logaddexp(0.0, z) - test["y"] * z


def player_accounts(rows):
    acc = []
    for _, g in rows.groupby("player_id", sort=False):
        col = "player_id_base" if "player_id_base" in g.columns else "player_id"
        acc.append(int(g[col].iloc[0]))
    return np.asarray(acc, dtype=np.int64)


def paired(a60, a16, meta, reps, player_reps):
    ids_t = a16["ids"]["test"]
    if not np.array_equal(ids_t, a60["ids"]["test"]):
        raise SystemExit("test chart sets differ between arms")
    if not np.array_equal(a16["ids"]["val"], a60["ids"]["val"]):
        raise SystemExit("val chart sets differ between arms")
    test = a16["test"]
    ww = weights("record", test["pn"], test["n_players"])
    acc_map = player_accounts(test["rows"])
    acc = acc_map[test["player"]]
    ms_chart = meta["beatmapset_id"].reindex(ids_t).fillna(-1).to_numpy(np.int64)
    res = {}
    for name, key in (("ext5", "ext5"), ("D", "D")):
        b60 = a60[key]["metrics"]["beta_record"]
        b16 = a16[key]["metrics"]["beta_record"]
        l60 = pair_loss(a60[key]["test"], test, b60)
        l16 = pair_loss(a16[key]["test"], test, b16)
        delta = l60 - l16
        point = float(np.average(delta, weights=ww))
        rng = np.random.default_rng(20261201)
        pb = dense_cluster_boot(delta, ww, acc, player_reps, rng)
        res[name] = {
            "delta": point,
            "ci_account_mapset": account_mapset_boot(delta, ww, acc, ms_chart[test["ia"]],
                                                     ms_chart[test["ib"]], reps, 20261201),
            "ci_player": [float(np.quantile(pb, 0.025)), float(np.quantile(pb, 0.975))],
            "reps": int(reps), "player_reps": int(player_reps),
            "n_pairs": int(len(delta)),
            "record_16s": float(np.average(l16, weights=ww)),
            "record_60s": float(np.average(l60, weights=ww)),
            "beta_16s": float(b16), "beta_60s": float(b60),
        }
    res["account_mapset_bootstrap_note"] = (
        "two-way Poisson cluster bootstrap over accounts and mapsets "
        "(seed 20261201); negative = 60 s better")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-table", default=SPLIT)
    ap.add_argument("--signals", default=SIG)
    ap.add_argument("--meta", default=META)
    ap.add_argument("--heads-16s", default=HEAD16)
    ap.add_argument("--heads-60s", default=HEAD60)
    ap.add_argument("--reps", type=int, default=600)
    ap.add_argument("--player-reps", type=int, default=2000)
    ap.add_argument("--check16", action="store_true", help="only run the 16 s arm (G0 gate)")
    ap.add_argument("--expect-ext5", type=float, default=None)
    ap.add_argument("--expect-d", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sp = pd.read_parquet(REPO / args.split_table)
    sp["beatmap_id"] = sp.beatmap_id.astype(np.int64)
    sp["loss"] = sp.loss.astype(np.float64)
    sig = pd.read_parquet(REPO / args.signals).drop_duplicates("beatmap_id").set_index("beatmap_id")
    meta = pd.read_csv(REPO / args.meta,
                       usecols=["beatmap_id", "hit_length", "beatmapset_id"]) \
        .drop_duplicates("beatmap_id").set_index("beatmap_id")

    paths16 = sorted(glob.glob(str(REPO / args.heads_16s)))
    print("[eval] 16s heads:", len(paths16), flush=True)
    a16 = arm_report(arm_16s(paths16, ("val", "test")), sp, sig, meta)
    res = {"protocol": {"heads_16s": [str(Path(p).relative_to(REPO)) for p in paths16],
                        "heads_60s": [], "reps": args.reps,
                        "player_reps": args.player_reps,
                        "ext5_features": ["D"] + EXTS},
           "arms": {"16s": {k: v for k, v in a16.items()
                            if k not in ("ids", "val", "test", "D", "ext5")},
                    "60s": None},
           "paired": None}
    res["arms"]["16s"]["D_metrics"] = a16["D"]["metrics"]
    res["arms"]["16s"]["ext5_metrics"] = a16["ext5"]["metrics"]
    res["arms"]["16s"]["ext5_weights"] = [float(x) for x in a16["ext5"]["weights"]]
    print("[eval] 16s D record=%.6f ext5 record=%.6f (per-head ext5 mean=%.6f sd=%.6f)"
          % (a16["D"]["metrics"]["record"], a16["ext5"]["metrics"]["record"],
             float(np.mean(a16["ext5_per_head"])), float(np.std(a16["ext5_per_head"], ddof=1))),
          flush=True)

    if args.check16:
        ok = True
        if args.expect_ext5 is not None:
            d = a16["ext5"]["metrics"]["record"] - args.expect_ext5
            print("[gate0] ext5 %.6f vs expected %.6f diff=%+.2e"
                  % (a16["ext5"]["metrics"]["record"], args.expect_ext5, d), flush=True)
            ok &= abs(d) <= 1e-6
        if args.expect_d is not None:
            d = a16["D"]["metrics"]["record"] - args.expect_d
            print("[gate0] D %.6f vs expected %.6f diff=%+.2e"
                  % (a16["D"]["metrics"]["record"], args.expect_d, d), flush=True)
            ok &= abs(d) <= 1e-6
        if args.expect_ext5 is not None or args.expect_d is not None:
            print("[gate0] PASS" if ok else "[gate0] FAIL", flush=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
        return 0 if ok else 1

    paths60 = sorted(glob.glob(str(REPO / args.heads_60s)))
    if not paths60:
        raise SystemExit("no 60 s heads matched %s" % args.heads_60s)
    print("[eval] 60s heads:", len(paths60), flush=True)
    a60 = arm_report(arm_60s(paths60, ("val", "test")), sp, sig, meta)
    res["protocol"]["heads_60s"] = [str(Path(p).relative_to(REPO)) for p in paths60]
    res["arms"]["60s"] = {"D_metrics": a60["D"]["metrics"],
                          "ext5_metrics": a60["ext5"]["metrics"],
                          "ext5_weights": [float(x) for x in a60["ext5"]["weights"]],
                          "D_coverage": a60["coverage"], "ext5_coverage": a60["coverage"],
                          "ext5_per_head": a60["ext5_per_head"]}
    res["arms"]["16s"]["ext5_per_head"] = a16["ext5_per_head"]
    print("[eval] 60s D record=%.6f ext5 record=%.6f (per-head ext5 mean=%.6f sd=%.6f)"
          % (a60["D"]["metrics"]["record"], a60["ext5"]["metrics"]["record"],
             float(np.mean(a60["ext5_per_head"])), float(np.std(a60["ext5_per_head"], ddof=1))),
          flush=True)
    pa = paired(a60, a16, meta, args.reps, args.player_reps)
    res["paired"] = pa
    for name in ("ext5", "D"):
        r = pa[name]
        print("[paired] %s delta=%+.6f CI(acc x mapset)=[%+.6f, %+.6f] "
              "CI(player)=[%+.6f, %+.6f]"
              % (name, r["delta"], r["ci_account_mapset"][0], r["ci_account_mapset"][1],
                 r["ci_player"][0], r["ci_player"][1]), flush=True)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, default=float) + "\n")
        print("[eval] ->", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
