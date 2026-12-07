#!/usr/bin/env python3
"""analyze_window_position_counterfactual -- paired stats for the H/M/T cores.

Reads cores_<split>.parquet + h_mean_<split>_native.npy (and the two control
files), recomputes d = h . w for the three frozen heads, and reports

  * B = d_H - d_T, H-M, M-T, per chart and chart-equal mean
  * first-round amplification dB = B(fixA0) - B(init)
  * unit-norm B / ||w||
  * chart bootstrap 95% intervals and positive-chart fractions
  * stratification by absolute time, note mass and LN share
  * per-position readout curves
  * PE-aligned and PE-only control contrasts
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HEADS = ["init", "fixA0", "final"]
WEIGHTS = {"init": "trace_w_init.npy", "fixA0": "trace_w_fixedA_0.npy",
           "final": "w_tp_d100_l0.001.npy"}
SPLIT_SEED = {"train": 0, "val": 1, "test": 2}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--heads-dir", required=True)
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def boot_stats(vals, n_boot: int, seed: int) -> dict:
    v = np.asarray(vals, np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    bm = v[idx].mean(1)
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
        "pos_frac": float((v > 0).mean()),
        "median": float(np.median(v)),
    }


def load_heads(heads_dir: Path) -> dict:
    return {h: np.load(heads_dir / WEIGHTS[h]).astype(np.float64) for h in HEADS}


def load_split(d: Path, split: str, heads: dict):
    f = d / ("cores_%s.parquet" % split)
    hf = d / ("h_mean_%s_native.npy" % split)
    if not f.exists() or not hf.exists():
        return None
    cores = pd.read_parquet(f)
    if len(cores) == 0:
        return None
    h = np.load(hf)
    if h.shape[0] != len(cores):
        raise SystemExit("%s: h rows %d != cores %d" % (split, h.shape[0], len(cores)))
    for name in HEADS:
        dh = h.astype(np.float64) @ heads[name]  # (N, 3)
        cores["d_%s_H" % name] = dh[:, 0]
        cores["d_%s_M" % name] = dh[:, 1]
        cores["d_%s_T" % name] = dh[:, 2]
        cores["B_%s" % name] = dh[:, 0] - dh[:, 2]
        cores["HM_%s" % name] = dh[:, 0] - dh[:, 1]
        cores["MT_%s" % name] = dh[:, 1] - dh[:, 2]
    return cores


def chart_means(cores: pd.DataFrame, col: str) -> pd.Series:
    return cores.groupby("beatmap_id")[col].mean()


def head_block(cores: pd.DataFrame, name: str, heads: dict, n_boot: int, seed: int):
    B = chart_means(cores, "B_%s" % name)
    HM = chart_means(cores, "HM_%s" % name)
    MT = chart_means(cores, "MT_%s" % name)
    wn = float(np.linalg.norm(heads[name]))
    out = {
        "B": boot_stats(B, n_boot, seed),
        "B_over_norm": boot_stats(B / wn, n_boot, seed + 1),
        "HM": boot_stats(HM, n_boot, seed + 2),
        "MT": boot_stats(MT, n_boot, seed + 3),
        "w_norm": wn,
    }
    for tag in ("ex0", "ex01"):
        col = "d_%s_H_%s" % (name, tag)
        if col in cores.columns:
            bx = cores.assign(_bx=cores[col] - cores["d_%s_T" % name])
            out["B_%s" % tag] = boot_stats(chart_means(bx, "_bx"), n_boot, seed + 4)
    sub = cores[cores["p_mass"] >= 2.0]
    if len(sub):
        out["B_ge2"] = boot_stats(chart_means(sub, "B_%s" % name), n_boot, seed + 5)
    return out


def strat_block(cores: pd.DataFrame, name: str):
    df = cores.copy()
    df["t_bin"] = pd.qcut(df["t_sec"], 4, labels=False, duplicates="drop")
    df["p_bin"] = pd.qcut(df["p_mass"], 4, labels=False, duplicates="drop")
    df["ln_bin"] = pd.cut(df["ln_share"], [-0.001, 0.001, 0.25, 0.5, 1.001],
                          labels=False)
    out = {}
    for key, col in (("t_sec", "t_bin"), ("p_mass", "p_bin"),
                     ("ln_share", "ln_bin")):
        rows = []
        for b, sub in df.groupby(col):
            if len(sub) == 0:
                continue
            rows.append({
                "bin": int(b) if pd.notna(b) else None,
                "n": int(len(sub)),
                "t_sec_mean": float(sub["t_sec"].mean()),
                "p_mass_mean": float(sub["p_mass"].mean()),
                "ln_share_mean": float(sub["ln_share"].mean()),
                "B_init": float(sub["B_init"].mean()),
                "B_fixA0": float(sub["B_fixA0"].mean()),
                "B_final": float(sub["B_final"].mean()),
                "dB_fixA0": float((sub["B_fixA0"] - sub["B_init"]).mean()),
            })
        out[key] = rows
    return out


def position_curve(d: Path, split: str, cores: pd.DataFrame):
    f = d / ("matched_token_scores_%s.parquet" % split)
    if not f.exists():
        return None
    tok = pd.read_parquet(f)
    tok = tok[tok.variant == "native"]
    if len(tok) == 0:
        return None
    out = {}
    for name in HEADS:
        out[name] = {}
        for v in ("H", "M", "T"):
            sub = tok[(tok["head"] == name) & (tok["view"] == v)]
            if len(sub) == 0:
                continue
            dbar = cores.set_index("core_key")["d_%s_%s" % (name, v)]
            sub = sub.copy()
            sub["dbar"] = sub["core_key"].map(dbar)
            g = sub.groupby("pos_in_core").agg(
                d_mean=("d_i", "mean"), n=("d_i", "size"))
            # within-core demeaned curve
            sub["d_center"] = sub["d_i"] - sub["dbar"]
            gc = sub.groupby("pos_in_core")["d_center"].mean()
            out[name][v] = {
                "pos": [int(x) for x in g.index],
                "d_mean": [float(x) for x in g["d_mean"]],
                "d_centered_mean": [float(x) for x in gc.reindex(g.index)],
                "n": [int(x) for x in g["n"]],
                "first_minus_last": float(g["d_mean"].iloc[0] - g["d_mean"].iloc[-1]),
            }
    return out


def control_block(d: Path, split: str, cores: pd.DataFrame, heads: dict,
                  n_boot: int, seed: int):
    out = {}
    # PE-aligned
    f = d / ("cores_%s_pealign.parquet" % split)
    hf = d / ("h_mean_%s_pealign.npy" % split)
    if f.exists() and hf.exists():
        pe = pd.read_parquet(f)
        if len(pe):
            h = np.load(hf)
            for name in HEADS:
                dh = h.astype(np.float64) @ heads[name]
                pe["B_%s" % name] = dh[:, 0] - dh[:, 2]
            native_map = cores.set_index("core_key")
            blk = {}
            for name in HEADS:
                bpe = pe.groupby("beatmap_id")["B_%s" % name].mean()
                bnat = pe.groupby("beatmap_id")["core_key"].apply(
                    lambda s: native_map.loc[s, "B_%s" % name].mean())
                diff = (bpe - bnat).dropna()
                blk[name] = {
                    "B_pealign": boot_stats(bpe, n_boot, seed + 10),
                    "B_native_subset": boot_stats(bnat, n_boot, seed + 11),
                    "B_pealign_minus_native": boot_stats(diff, n_boot, seed + 12),
                }
            out["pealign"] = blk
    # PE-only
    f = d / ("cores_%s_peonly.parquet" % split)
    hf = d / ("h_mean_%s_peonly.npy" % split)
    if f.exists() and hf.exists():
        po = pd.read_parquet(f)
        if len(po):
            h = np.load(hf)
            blk = {}
            for name in HEADS:
                dh = h.astype(np.float64) @ heads[name]
                po["B_%s" % name] = dh[:, 0] - dh[:, 2]   # P100 - P680
                po["B12_%s" % name] = dh[:, 0] - dh[:, 1]
                po["B23_%s" % name] = dh[:, 1] - dh[:, 2]
                b = po.groupby("beatmap_id")["B_%s" % name].mean()
                b12 = po.groupby("beatmap_id")["B12_%s" % name].mean()
                b23 = po.groupby("beatmap_id")["B23_%s" % name].mean()
                blk[name] = {
                    "B_P100_minus_P680": boot_stats(b, n_boot, seed + 20),
                    "B_P100_minus_P390": boot_stats(b12, n_boot, seed + 21),
                    "B_P390_minus_P680": boot_stats(b23, n_boot, seed + 22),
                }
            out["peonly"] = blk
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    d = Path(args.dir)
    heads_dir = Path(args.heads_dir)
    heads = load_heads(heads_dir)
    summary = {
        "protocol": {
            "dir": str(d), "heads_dir": str(heads_dir),
            "heads": {h: WEIGHTS[h] for h in HEADS},
            "B": "d_H - d_T on the 20-token core, p-weighted core mean",
            "aggregation": "mean over cores within chart, then chart-equal",
            "bootstrap": "chart-level paired bootstrap",
            "n_boot": int(args.n_boot), "seed": int(args.seed),
        },
        "splits": {},
    }
    txt = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        cores = load_split(d, split, heads)
        if cores is None:
            summary["splits"][split] = {"status": "missing_or_empty"}
            continue
        n_charts = int(cores.beatmap_id.nunique())
        blk = {
            "n_charts": n_charts, "n_cores": int(len(cores)),
            "t_sec_range": [float(cores.t_sec.min()), float(cores.t_sec.max())],
            "p_mass_mean": float(cores.p_mass.mean()),
            "frac_single_token_core": float((cores.n_tokens_p == 1).mean()),
        }
        for name in HEADS:
            blk[name] = head_block(cores, name, heads, args.n_boot,
                                   args.seed + SPLIT_SEED.get(split, 0))
        # first-round amplification
        dB = chart_means(cores, "B_fixA0") - chart_means(cores, "B_init")
        dB = dB.dropna()
        blk["dB_fixA0_minus_init"] = boot_stats(dB, args.n_boot, args.seed + 30)
        ge2 = cores[cores["p_mass"] >= 2.0]
        if len(ge2):
            blk["dB_ge2"] = boot_stats(
                chart_means(ge2, "B_fixA0") - chart_means(ge2, "B_init"),
                args.n_boot, args.seed + 31)
        b0 = chart_means(cores, "B_init")
        b1 = chart_means(cores, "B_fixA0")
        blk["B_init_mean"] = float(b0.mean())
        blk["B_fixA0_mean"] = float(b1.mean())
        blk["amplification_ratio"] = float((b1.mean() - b0.mean()) / b0.mean()) \
            if b0.mean() != 0 else None
        ci = blk["dB_fixA0_minus_init"].get("ci")
        blk["dB_verdict"] = ("small" if ci and ci[0] > -0.1 and ci[1] < 0.1
                             else "not_small")
        blk["strat"] = strat_block(cores, "init")
        blk["position_curve"] = position_curve(d, split, cores)
        blk["controls"] = control_block(d, split, cores, heads, args.n_boot,
                                       args.seed + SPLIT_SEED.get(split, 0))
        summary["splits"][split] = blk

        txt.append("== %s: %d charts, %d cores" % (split, n_charts, len(cores)))
        for name in HEADS:
            b = blk[name]["B"]
            txt.append("  %-6s B=%+.4f [%+.4f,%+.4f] pos=%.2f  B/|w|=%+.4f"
                       % (name, b["mean"], b["ci"][0], b["ci"][1], b["pos_frac"],
                          blk[name]["B_over_norm"]["mean"]))
        dd = blk["dB_fixA0_minus_init"]
        txt.append("  dB(fixA0-init)=%+.4f [%+.4f,%+.4f] pos=%.2f (%s)"
                   % (dd["mean"], dd["ci"][0], dd["ci"][1], dd["pos_frac"],
                      blk["dB_verdict"]))
        txt.append("  B: init=%+.4f fixA0=%+.4f" % (blk["B_init_mean"], blk["B_fixA0_mean"]))
        if "pealign" in blk["controls"]:
            for name in HEADS:
                x = blk["controls"]["pealign"][name]["B_pealign_minus_native"]
                txt.append("  PE-align diff %-6s %+.4f [%+.4f,%+.4f] pos=%.2f"
                           % (name, x["mean"], x["ci"][0], x["ci"][1], x["pos_frac"]))
        if "peonly" in blk["controls"]:
            for name in HEADS:
                x = blk["controls"]["peonly"][name]["B_P100_minus_P680"]
                txt.append("  PE-only  diff %-6s %+.4f [%+.4f,%+.4f] pos=%.2f"
                           % (name, x["mean"], x["ci"][0], x["ci"][1], x["pos_frac"]))
        txt.append("")

    out = Path(args.out) if args.out else d / "summary.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    (d / "summary.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))
    print("summary -> %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
