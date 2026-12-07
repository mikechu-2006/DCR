#!/usr/bin/env python
"""Post-hoc chart-length subgroup diagnostics for the radius readout matrix.

Reuses eval_radius_depth.py pair construction, betas and loss aggregation, and
adds subgroups that were NOT pre-registered:

  all
  both_le120                 both charts <= 120 s
  both_le500_one_300_500     pre-registered long subgroup (recomputed as sanity)
  both_300_500               both charts in 300-500 s

For every split/subgroup it reports BD3z-B, BD3-B and the B main delta
(L512-L128), each with a player_id_base cluster bootstrap, plus the
short-vs-long interaction for the same contrasts on one shared resample stream.

These are descriptive diagnostics, not pre-registered tests.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_radius_depth as E  # noqa: E402
from fit_core_readout import fit_beta  # noqa: E402

ARMS = ("B", "BD3", "BD3z")
SPLITS = ("val", "test")


def ci95(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def delta_entry(recs, recmat, keys, lk, rk, n_pairs, n_cl):
    vec = recmat[:, keys.index(rk)] - recmat[:, keys.index(lk)]
    return {
        "left": lk, "right": rk,
        "left_record": float(recs[lk]), "right_record": float(recs[rk]),
        "point": float(recs[rk] - recs[lk]),
        "ci95": ci95(vec),
        "n_pairs": int(n_pairs), "n_clusters": int(n_cl),
        "reps": int(len(vec)),
    }


def boot_group(pd_, mask, xs, betas, split, reps, seed, tag):
    cl = pd_["cl"][mask]
    _u, inv = np.unique(cl, return_inverse=True)
    n = int(inv.max()) + 1 if len(inv) else 0
    w = pd_["w"][mask].astype(np.float64)
    keys = list(xs.keys())
    sums = {}
    for k in keys:
        loss = E.loss_values(xs[k][split], betas[k], pd_)
        sums[k] = E.sums_from_loss(loss[mask], w, inv.astype(np.int64), n)
    recmat = E.bootstrap_records([sums[k] for k in keys], n, reps, tag, seed)
    recs = {k: E.record_of(sums[k]) for k in keys}
    return keys, recs, recmat, n


def joint_boot(pd_, u_mask, sub_masks, xs, betas, split, reps, seed, tag):
    idx = np.flatnonzero(u_mask)
    cl = pd_["cl"][idx]
    _u, inv = np.unique(cl, return_inverse=True)
    n = int(inv.max()) + 1 if len(inv) else 0
    w = pd_["w"][idx].astype(np.float64)
    keys = list(xs.keys())
    subs = list(sub_masks.keys())
    sums = {}
    for k in keys:
        loss = E.loss_values(xs[k][split], betas[k], pd_)[idx]
        sums[k] = {s: E.sums_from_loss(loss[sub_masks[s]], w[sub_masks[s]],
                                       inv[sub_masks[s]].astype(np.int64), n)
                   for s in subs}
    rng = np.random.default_rng([int(seed), int(zlib.crc32(str(tag).encode()))])
    out = {k: {s: np.empty(reps) for s in subs} for k in keys}
    for r in range(reps):
        pick = rng.integers(0, n, size=n)
        cnt = np.bincount(pick, minlength=n).astype(np.float64)
        for k in keys:
            for s in subs:
                sm = sums[k][s]
                out[k][s][r] = float(cnt @ sm["wl"] / max(1e-12, cnt @ sm["sw"]))
    return keys, subs, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix-root",
                    default="results/s512l_attention_radius_20261205/matrix")
    ap.add_argument("--epochs-json",
                    default="results/s512l_attention_radius_20261205/epoch_plan_eval.json")
    ap.add_argument("--split-table",
                    default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--manifest",
                    default="data/processed/full_chart_segments.parquet")
    ap.add_argument("--out",
                    default="results/s512l_attention_radius_20261205/diag/subgroup_extra.json")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta-mode", choices=["own", "shared_b"], default="own",
                    help="own: each arm uses its own val-fit beta; shared_b: every arm in a "
                         "radius reuses that radius B beta (beta-sensitivity check)")
    ap.add_argument("--frame-hz", type=float, default=100.0)
    ap.add_argument("--token-hz", type=float, default=50.0)
    ap.add_argument("--radius-128", dest="radius_128", default="l128")
    ap.add_argument("--radius-512", dest="radius_512", default="l512")
    args = ap.parse_args()

    root = Path(args.matrix_root)
    ep = json.loads(Path(args.epochs_json).read_text())
    sel = {}
    for r in (args.radius_128, args.radius_512):
        v = ep[r]
        sel[r] = v if isinstance(v, str) else v.get("epoch", v)
    radii = [args.radius_128, args.radius_512]

    raw = {}
    for r in radii:
        for arm in ARMS:
            base = root / r / sel[r] / arm / "ensemble"
            raw[(r, arm)] = {sp: E.load_scores(base / f"scores_{sp}.parquet")
                             for sp in SPLITS}
    val_ids = sorted(set.intersection(*[set(d["val"].index) for d in raw.values()]))
    test_ids = sorted(set.intersection(*[set(d["test"].index) for d in raw.values()]))

    split_df = pd.read_parquet(args.split_table)
    split_df["beatmap_id"] = split_df["beatmap_id"].astype(np.int64)
    pair_tabs = {
        "val": E.build_pairs(split_df, "val", val_ids, args.seed, "diag"),
        "test": E.build_pairs(split_df, "test", test_ids, args.seed, "diag"),
    }
    xs, betas = {}, {}
    for k, d in raw.items():
        xv = d["val"].reindex(val_ids).to_numpy(np.float64)
        xt = d["test"].reindex(test_ids).to_numpy(np.float64)
        b, _ = fit_beta(xv, pair_tabs["val"]["ia"], pair_tabs["val"]["ib"],
                        pair_tabs["val"]["y"], pair_tabs["val"]["w"])
        betas[k] = float(b)
        xs[k] = {"val": xv, "test": xt}

    if args.beta_mode == "shared_b":
        for k in list(betas):
            betas[k] = betas[(k[0], "B")]

    man = E.load_manifest(Path(args.manifest))
    sec = (man["n_frames"].astype(np.float64) / args.frame_hz).to_dict()
    tok = (man["n_tokens"].astype(np.float64) / args.token_hz).to_dict()

    def make_masks(pd_):
        ids = pd_["ids"]
        ia, ib = ids[pd_["ia"]], ids[pd_["ib"]]
        la = np.asarray([sec[int(b)] for b in ia], np.float64)
        lb = np.asarray([sec[int(b)] for b in ib], np.float64)
        both_le500 = (la <= 500.0) & (lb <= 500.0)
        return {
            "all": np.ones(len(la), bool),
            "both_le120": (la <= 120.0) & (lb <= 120.0),
            "both_le500_one_300_500": both_le500 & (np.maximum(la, lb) >= 300.0),
            "both_300_500": (la >= 300.0) & (la <= 500.0) & (lb >= 300.0) & (lb <= 500.0),
        }

    out = {
        "schema": "dcr.radius_subgroup_diag.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "note": ("POST-HOC diagnostics. Betas are per-arm full-val fits, frozen inside "
                 "subgroups; cluster bootstrap resamples player_id_base clusters."),
        "inputs": {
            "matrix_root": str(root), "epochs": sel,
            "split_table": args.split_table, "manifest": args.manifest,
            "reps": args.reps, "seed": args.seed,
        },
        "beta_mode": args.beta_mode,
        "betas": {f"{r}/{a}": betas[(r, a)] for r in radii for a in ARMS},
        "splits": {},
    }

    for split in SPLITS:
        pd_ = pair_tabs[split]
        masks = make_masks(pd_)
        s_out = {"n_pairs": int(pd_["n_pairs"]), "n_charts": int(pd_["n_charts"]),
                 "n_players": int(pd_["n_players"]), "subgroups": {}}
        for name, mask in masks.items():
            if int(mask.sum()) == 0:
                s_out["subgroups"][name] = {"n_pairs": 0, "warning": "empty subgroup"}
                continue
            keys, recs, recmat, n = boot_group(pd_, mask, xs, betas, split,
                                               args.reps, args.seed, f"{split}:{name}")
            ids = pd_["ids"]
            ia, ib = ids[pd_["ia"][mask]], ids[pd_["ib"][mask]]
            charts = np.unique(np.concatenate([ia, ib]))
            secs = np.asarray([sec[int(b)] for b in charts], np.float64)
            tokv = np.asarray([tok[int(b)] for b in charts], np.float64)
            entry = {
                "definition": name,
                "n_pairs": int(mask.sum()),
                "n_players": int(len(np.unique(pd_["cl"][mask]))),
                "n_charts": int(len(charts)),
                "chart_sec_mean": float(secs.mean()),
                "chart_sec_median": float(np.median(secs)),
                "input_sec_mean": float(tokv.mean()),
                "input_sec_median": float(np.median(tokv)),
                "records": {f"{k[0]}/{k[1]}": float(recs[k]) for k in keys},
                "contrasts": {},
            }
            def add(entry_name, lk, rk):
                entry["contrasts"][entry_name] = delta_entry(
                    recs, recmat, keys, lk, rk, int(mask.sum()), n)
            for r in radii:
                add(f"{r}/BD3z_minus_B", (r, "B"), (r, "BD3z"))
                add(f"{r}/BD3_minus_B", (r, "B"), (r, "BD3"))
            add("B_main_l512_minus_l128", (args.radius_128, "B"),
                (args.radius_512, "B"))
            add("BD3z_main_l512_minus_l128", (args.radius_128, "BD3z"),
                (args.radius_512, "BD3z"))
            s_out["subgroups"][name] = entry

        # short-vs-long interactions on a shared resample stream
        inter = {}
        short_m = masks["both_le120"]
        long_m = masks["both_le500_one_300_500"]
        if short_m.any() and long_m.any():
            u = short_m | long_m
            sub_masks = {
                "short_le120": short_m[u],
                "long_300_500": long_m[u],
            }
            keys, subs, bm = joint_boot(pd_, u, sub_masks, xs, betas, split,
                                        args.reps, args.seed, f"{split}:short-long")
            for r in radii:
                for arm in ("BD3z", "BD3"):
                    lk, rk = (r, "B"), (r, arm)
                    d = {s: bm[rk][s] - bm[lk][s] for s in subs}
                    vec = d["long_300_500"] - d["short_le120"]
                    inter[f"{r}/{arm}_minus_B_long_minus_short"] = {
                        "short_le120_point": float(np.nanmean(d["short_le120"])),
                        "long_300_500_point": float(np.nanmean(d["long_300_500"])),
                        "delta_long_minus_short": float(np.nanmean(vec)),
                        "ci95": ci95(vec),
                        "reps": int(args.reps),
                        "note": "positive => contrast is worse (larger NLL) on long charts",
                    }
            d = {s: bm[(args.radius_512, "B")][s] - bm[(args.radius_128, "B")][s] for s in subs}
            vec = d["long_300_500"] - d["short_le120"]
            inter["B_main_long_minus_short"] = {
                "short_le120_point": float(np.nanmean(d["short_le120"])),
                "long_300_500_point": float(np.nanmean(d["long_300_500"])),
                "delta_long_minus_short": float(np.nanmean(vec)),
                "ci95": ci95(vec),
            }
        s_out["interactions_short_vs_long"] = inter
        out["splits"][split] = s_out

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[done]", outp, "betas:", {k: round(v, 6) for k, v in out["betas"].items()})
    for split in SPLITS:
        for name, g in out["splits"][split]["subgroups"].items():
            if "contrasts" not in g:
                continue
            row = [split, name, str(g["n_pairs"]), str(g["n_players"])]
            for cname in (f"{radii[1]}/BD3z_minus_B", f"{radii[1]}/BD3_minus_B",
                          "B_main_l512_minus_l128"):
                c = g["contrasts"][cname]
                row.append(f"{c['point']:+.5f} [{c['ci95'][0]:+.5f},{c['ci95'][1]:+.5f}]")
            print(" | ".join(row))
        for k, v in out["splits"][split]["interactions_short_vs_long"].items():
            print(split, k, f"{v['delta_long_minus_short']:+.5f} "
                  f"[{v['ci95'][0]:+.5f},{v['ci95'][1]:+.5f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
