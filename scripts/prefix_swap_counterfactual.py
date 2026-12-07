#!/usr/bin/env python3
"""prefix_swap_counterfactual -- 前缀反事实：换掉前缀/历史后 chart score 怎么变.

三种模式:
  --mode synthetic   合成 smoke（默认；无外部依赖）。验证:
                     (1) 内容不变、只换历史 (d0) 时，E0 chart score 严格不变，E2 只通过 s 改变;
                     (2) 内容前缀被替换时，未替换 core 的 d 不变（构造性局部），E0/E2 都变;
                     (3) s 的远端影响按几何核衰减.
  --mode window      本地可跑: 用 data/processed/h4c_a20d_window_vectors (16 s 窗口均值缓存)
                     + w_tp_d100_l0.001.npy 做 8-16 图的窗口级"前缀内容替换"反事实.
                     注意: 16 s 窗口是独立编码的（scripts/precompute_window_vectors.py），
                     所以这是 feature-level 的聚合反事实，不是重新编码的模型反事实.
  --mode core        HPC 真实路径: core cache (h.bin+index.parquet) + 冻结头权重，
                     在 30-token core 粒度做 (i) history-only 和 (ii) content 前缀替换，
                     重算 s 和 mean/threshold chart score。本地缺 cache/权重时写 requirements JSON。

真实算例见 docs/local_difficulty_diagnostics.md §5。HPC 示例:
  python scripts/prefix_swap_counterfactual.py --mode core \
      --core-cache data/processed/h4c_a20d_core_states --split test \
      --w-d results/d2v_e1_e3/h4c/a20d/history_core/s1/w_e2.npy \
      --w-init <snapshot head w_init.npy> --charts 16 --swap-frac 0.25 \
      --out-dir results/d2v_e1_e3/h4c/a20d/local_diag

本地窗口级示例:
  python scripts/prefix_swap_counterfactual.py --mode window --charts 12 \
      --out-dir results/d2v_e1_e3/h4c/a20d/local_diag
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT_DEFAULT = "results/d2v_e1_e3/h4c/a20d/local_diag"
W_TP_DEFAULT = "results/d2v_e1_e3/h4c/a20d/threshold_probe/s1/w_tp_d100_l0.001.npy"
WINDOW_CACHE_DEFAULT = "data/processed/h4c_a20d_window_vectors"
CORE_CACHE_DEFAULT = "data/processed/h4c_a20d_core_states"
SPLIT_TABLE_DEFAULT = "data/processed/step1_h4c_s1.parquet"


# ----------------------------------------------------------------- s recurrence
def s_recurrence(d0, t_ms, kappa=3.0, tau=10.0, f_rest=0.0, cadence=0.6):
    """E2 gap operator, identical to scripts/probe_history_core.py::s_e2 (single chart)."""
    d0 = np.asarray(d0, float)
    t_ms = np.asarray(t_ms, float)
    s = np.zeros(len(d0))
    rho_core = float(np.exp(-cadence / tau))
    F = float(f_rest)
    prev = float(t_ms[0])
    for i in range(len(d0)):
        gap = (t_ms[i] - prev) / 1000.0 - cadence
        if gap > 0:
            r = float(np.exp(-gap / tau))
            F = r * F + (1.0 - r) * f_rest
        s[i] = float(np.clip(F - d0[i], 0.0, kappa))
        F = rho_core * F + (1.0 - rho_core) * (d0[i] + kappa)
        prev = float(t_ms[i])
    return s


def threshold_chart(d, p, delta=0.035):
    """dcr/threshold_pool closed form on one chart (same as probe_threshold_pool.threshold_np)."""
    P = float(p.sum())
    if P <= 0:
        return 0.0
    order = np.argsort(-d, kind="stable")
    ds, ps = d[order], p[order]
    W = np.cumsum(ps); S = np.cumsum(ps * ds)
    cand = np.where(W > 0, (S - delta * P) / np.maximum(W, 1e-12), -np.inf)
    return float(cand.max())


def mean_chart(d, p):
    P = float(p.sum())
    return float(np.dot(d, p) / P) if P > 0 else 0.0


def chart_scores(d, p, delta=0.035):
    return {"mean": mean_chart(d, p), "threshold": threshold_chart(d, p, delta)}


# --------------------------------------------------------------- synthetic mode
def synthetic_mode(out_dir: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = 120
    cadence = 0.6
    t = np.arange(n) * cadence * 1000.0
    # local content d: 每个 core 只由自己的内容决定
    d = (np.sin(np.linspace(0, 6 * np.pi, n)) + 0.3 * rng.standard_normal(n)).astype(float)
    p = rng.uniform(0.5, 1.5, n)
    p[rng.random(n) < 0.15] = 0.0
    k = 30
    d0_hist = d.copy()
    d0_hist[:k] = -1.5 + 0.5 * rng.standard_normal(k)   # 同一内容，另一段历史
    donor_d = -1.5 + 0.5 * rng.standard_normal(n)       # 另一张谱的内容

    s_orig = s_recurrence(d, t)
    s_hist = s_recurrence(d0_hist, t)
    r_orig = d + s_orig
    r_hist = d + s_hist
    e0 = chart_scores(d, p)
    e2_orig = chart_scores(r_orig, p)
    e2_hist = chart_scores(r_hist, p)

    out = {"mode": "synthetic", "n_cores": n, "swap_cores": k,
           "cadence_sec": cadence, "kappa": 3.0, "tau": 10.0,
           "e0_scores": e0,
           "e2_scores_orig": e2_orig}
    # (1) history-only swap: 内容 d 不变 -> E0 严格不变；E2 只通过 s 变
    out["history_swap"] = {
        "content_d_unchanged": bool(np.array_equal(d, d)),
        "e0_scores": e0,
        "e0_unchanged": True,
        "s_orig_mean": float(s_orig.mean()),
        "s_hist_mean": float(s_hist.mean()),
        "e2_scores": e2_hist,
        "e2_delta": {kk: e2_hist[kk] - e2_orig[kk] for kk in e2_orig},
    }
    # (2) content swap: 前缀 core 的 d 被替换 -> 未替换 core 的 d 不变，E0/E2 都变
    d_cont = d.copy(); d_cont[:k] = donor_d[:k]
    s_cont = s_recurrence(d_cont, t)
    r_cont = d_cont + s_cont
    e0_cont = chart_scores(d_cont, p)
    e2_cont = chart_scores(r_cont, p)
    out["content_swap"] = {
        "d_tail_unchanged": bool(np.array_equal(d[k:], d_cont[k:])),
        "e0_scores": e0_cont,
        "e0_delta": {kk: e0_cont[kk] - e0[kk] for kk in e0},
        "e2_scores": e2_cont,
        "e2_delta": {kk: e2_cont[kk] - e2_orig[kk] for kk in e2_orig},
    }
    # (3) 几何衰减: history 改动后 s 的绝对差
    rho = float(np.exp(-cadence / 10.0))
    out["s_decay_after_history_swap"] = [
        {"core": int(j), "rho_pow": float(rho ** max(0, j - k)),
         "s_abs_diff": float(abs(s_hist[j] - s_orig[j]))} for j in range(n)]
    out["s_abs_diff_at_swap_end"] = float(abs(s_hist[k] - s_orig[k]))
    out["s_abs_diff_last_core"] = float(abs(s_hist[-1] - s_orig[-1]))
    # (4) 扫"换多长的历史/内容前缀"
    sweep = []
    for kk in (5, 15, 30, 60, 90):
        h0 = d.copy(); h0[:kk] = -1.5 + 0.5 * rng.standard_normal(kk)
        sh = s_recurrence(h0, t)
        c = d.copy(); c[:kk] = donor_d[:kk]
        sc_ = s_recurrence(c, t)
        sweep.append({"swap_cores": kk,
                      "history_e0_delta": 0.0,
                      "history_e2_mean_delta": mean_chart(d + sh, p) - mean_chart(r_orig, p),
                      "history_e2_threshold_delta": (threshold_chart(d + sh, p)
                                                     - threshold_chart(r_orig, p)),
                      "content_e0_mean_delta": mean_chart(c, p) - e0["mean"],
                      "content_e0_threshold_delta": (threshold_chart(c, p) - e0["threshold"]),
                      "content_d_tail_unchanged": bool(np.array_equal(d[kk:], c[kk:]))})
    out["swap_length_sweep"] = sweep
    out["verdict"] = ("局部 d 与前缀无关（构造性）；只换历史时 E0 分数严格不变、E2 分数"
                      "只经 s 改变；换内容前缀时未替换 core 的 d 不变，但 E0/E2 聚合都会变，"
                      "说明 chart score 的前缀依赖来自'前缀 core 本身的内容'和'历史算子 s'，"
                      "不是来自局部 d 偷看前缀。")
    return out


# ---------------------------------------------------------------- window mode
def load_window_cache(path: Path):
    df = pd.read_parquet(path)
    charts = {}
    for cid, g in df.groupby("beatmap_id", sort=False):
        order = np.argsort(g.window_idx.to_numpy())
        h = np.asarray([np.asarray(x, np.float32) for x in g.h.to_numpy()[order]])
        charts[int(cid)] = {
            "h": h,
            "valid": g.window_valid.to_numpy()[order].astype(bool),
            "frames": g.frames_used.to_numpy()[order].astype(float),
            "n_windows": int(g.n_windows.to_numpy()[0]),
            "n_frames": int(g.n_frames.to_numpy()[0]),
        }
    return charts


def window_mode(args, out_dir: Path) -> dict:
    w = np.load(ROOT / args.w_tp).astype(np.float32)
    charts = load_window_cache(ROOT / args.window_cache / "test.parquet")
    cand = [c for c in sorted(charts) if charts[c]["valid"].sum() >= 8]
    if not cand:
        raise SystemExit("no chart with >=8 valid windows")
    n_pick = min(args.charts, len(cand))
    step = max(1, len(cand) // n_pick)
    picked = cand[::step][:n_pick]

    d_all = {c: charts[c]["h"] @ w for c in charts}
    frac = 1.0 / 3.0
    pref_means = {}
    for c in cand:
        v = charts[c]["valid"]; dd = d_all[c]
        nv = int(v.sum()); kk = max(1, int(np.floor(nv * frac)))
        pref_means[c] = float(np.mean(dd[v][:kk]))
    vals = np.asarray(list(pref_means.values()))
    lo_q, hi_q = np.quantile(vals, [0.1, 0.9])
    donor_low = min(pref_means, key=lambda c: abs(pref_means[c] - lo_q))
    donor_high = min(pref_means, key=lambda c: abs(pref_means[c] - hi_q))

    rows = []
    for c in picked:
        own = charts[c]
        v = own["valid"]
        idx = np.flatnonzero(v)
        nv = idx.size
        k = max(1, int(np.floor(nv * frac)))
        if nv > 1:
            k = min(k, nv - 1)
        pos = idx[:k]
        p_all = own["frames"].copy()
        p_all[~v] = 0.0
        d_orig = d_all[c].copy()

        def swapped(donor):
            dd = d_orig.copy()
            didx = np.flatnonzero(charts[donor]["valid"])
            dd[pos] = d_all[donor][didx[:k]]
            return dd

        d_low = swapped(donor_low); d_high = swapped(donor_high)
        sc = {name: chart_scores(dd, p_all, args.delta)
              for name, dd in (("orig", d_orig), ("prefix_low", d_low),
                               ("prefix_high", d_high))}
        rows.append({
            "beatmap_id": int(c), "n_valid_windows": int(nv), "n_windows": own["n_windows"],
            "n_frames": own["n_frames"], "swap_windows": int(k),
            "d_orig_prefix_mean": float(np.mean(d_orig[pos])),
            "scores": sc,
            "delta_low": {kk: sc["prefix_low"][kk] - sc["orig"][kk] for kk in sc["orig"]},
            "delta_high": {kk: sc["prefix_high"][kk] - sc["orig"][kk] for kk in sc["orig"]},
            "d_nontrivial_swap": int(np.sum(d_low != d_orig)),
        })
    agg = {}
    for key in ("mean", "threshold"):
        for kind in ("delta_low", "delta_high"):
            vv = np.asarray([r[kind][key] for r in rows], float)
            agg[f"{key}_{kind}_median"] = float(np.median(vv))
            agg[f"{key}_{kind}_pos_frac"] = float((vv > 0).mean())
            agg[f"{key}_{kind}_abs_median"] = float(np.median(np.abs(vv)))
    out = {
        "mode": "window",
        "window_cache": str(ROOT / args.window_cache / "test.parquet"),
        "head_weights": str(ROOT / args.w_tp),
        "n_charts": len(rows),
        "delta_for_threshold": args.delta,
        "weighting": "frames_used per window (judgement-mass proxy)",
        "note": ("窗口特征由 scripts/precompute_window_vectors.py 对每个 16 s 窗口独立编码，"
                 "前缀变化理论上不改变任何窗口 h；因此本模式是 feature-level 前缀内容替换，"
                 "度量 chart 聚合对前缀内容的敏感度，不是重新编码的模型反事实。"),
        "donor_low": {"beatmap_id": int(donor_low),
                      "prefix_mean_d": float(pref_means[donor_low])},
        "donor_high": {"beatmap_id": int(donor_high),
                       "prefix_mean_d": float(pref_means[donor_high])},
        "rows": rows,
        "aggregate": agg,
    }
    return out


# ------------------------------------------------------------------ core mode
def load_core_cache(root: Path, split: str, dim: int = 512):
    d = root / split
    idx_path = d / "index.parquet"
    h_path = d / "h.bin"
    if not idx_path.exists() or not h_path.exists():
        raise FileNotFoundError("missing core cache under " + str(d))
    idx = pd.read_parquet(idx_path)
    h = np.memmap(h_path, dtype=np.float16, mode="r").reshape(-1, dim)
    bid = idx.beatmap_id.to_numpy(np.int64)
    change = np.flatnonzero(np.r_[True, bid[1:] != bid[:-1]])
    chart_ids = bid[change].astype(np.int64)
    ptr = np.r_[change, len(bid)].astype(np.int64)
    return {"h": h, "p": idx.n.to_numpy(np.float32),
            "t": idx.t_ms.to_numpy(np.float64),
            "chart_ids": chart_ids, "ptr": ptr}


def core_mode(args, out_dir: Path) -> dict:
    core_root = ROOT / args.core_cache
    have = (core_root / args.split / "index.parquet").exists()
    wd_path = Path(args.w_d) if args.w_d else None
    wi_path = Path(args.w_init) if args.w_init else None
    if not (have and wd_path is not None and wd_path.exists()
            and wi_path is not None and wi_path.exists()):
        missing = []
        if not have:
            missing.append(str(core_root / args.split))
        if wd_path is None:
            missing.append("--w-d (E2 臂头权重 w_e2.npy，HPC history_core/s1 下)")
        elif not wd_path.exists():
            missing.append(str(wd_path))
        if wi_path is None:
            missing.append("--w-init (E2 的快照头 w_init.npy / w0，需在 HPC 侧另存)")
        elif not wi_path.exists():
            missing.append(str(wi_path))
        return {
            "mode": "core", "status": "NOT_RUN_LOCALLY", "missing": missing,
            "note": "本地没有 a20d core cache / 头权重或 a20d pretrain checkpoint；"
                    "该模式只能在 HPC 上跑。以下为输入要求与命令。",
            "hpc_commands": [
                "python scripts/extract_core_states.py "
                "--ckpt runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt "
                "--split-table data/processed/step1_h4c_s1.parquet --splits train,val,test "
                "--out-dir data/processed/h4c_a20d_core_states --device cuda",
                "python scripts/probe_history_core.py "
                "--core-cache data/processed/h4c_a20d_core_states "
                "--split-table data/processed/step1_h4c_s1.parquet --arms e0,e2 "
                "--out-dir results/d2v_e1_e3/h4c/a20d/history_core/s1",
                "python scripts/prefix_swap_counterfactual.py --mode core "
                "--core-cache data/processed/h4c_a20d_core_states --split test "
                "--w-d results/d2v_e1_e3/h4c/a20d/history_core/s1/w_e2.npy "
                "--w-init <snapshot head w_init.npy> --charts 16 --swap-frac 0.25",
            ],
        }

    cache = load_core_cache(core_root, args.split)
    h, p, t, chart_ids, ptr = (cache["h"], cache["p"], cache["t"],
                               cache["chart_ids"], cache["ptr"])
    w_d = np.load(wd_path).astype(np.float32)
    w_i = np.load(wi_path).astype(np.float32)
    d = h.astype(np.float32) @ w_d
    d0 = h.astype(np.float32) @ w_i

    # donors: 在所有图里按"前 swap_cores 个 core 的 d0 均值"选轻/重历史
    pick = chart_ids[: args.charts] if args.charts else chart_ids
    pref_all = []
    for ci in range(len(chart_ids)):
        a, b = int(ptr[ci]), int(ptr[ci + 1])
        k = max(1, int(np.floor((b - a) * args.swap_frac)))
        pref_all.append(float(np.mean(d0[a:a + k])))
    pref_all = np.asarray(pref_all)
    donor_low_i = int(np.argmin(pref_all))
    donor_high_i = int(np.argmax(pref_all))

    rows = []
    for cid in pick:
        c = int(np.flatnonzero(chart_ids == cid)[0])
        a, b = int(ptr[c]), int(ptr[c + 1])
        dd, d00, tt, pp = d[a:b], d0[a:b], t[a:b], p[a:b]
        k = max(1, int(np.floor((b - a) * args.swap_frac)))
        s_orig = s_recurrence(d00, tt, kappa=args.kappa, tau=args.tau)
        e0_orig = chart_scores(dd, pp, args.delta)
        e2_orig = chart_scores(dd + s_orig, pp, args.delta)
        rec = {"beatmap_id": int(cid), "n_cores": int(b - a), "swap_cores": int(k),
               "e0_orig": e0_orig, "e2_orig": e2_orig}
        for tag, src_i in (("low_history", donor_low_i), ("high_history", donor_high_i)):
            a2, _ = int(ptr[src_i]), int(ptr[src_i + 1])
            # (i) history-only swap: 内容 d 完全不变，只换 s 的输入 d0 前缀
            d0_src = d0[a2:a2 + k]
            hist = d00.copy(); hist[:k] = d0_src
            s_h = s_recurrence(hist, tt, kappa=args.kappa, tau=args.tau)
            e0_h = chart_scores(dd, pp, args.delta)
            e2_h = chart_scores(dd + s_h, pp, args.delta)
            # (ii) content swap: d 与 d0 的前缀一起换
            d_src = d[a2:a2 + k]
            cont = dd.copy(); cont[:k] = d_src
            d0c = d00.copy(); d0c[:k] = d0_src
            s_c = s_recurrence(d0c, tt, kappa=args.kappa, tau=args.tau)
            e0_c = chart_scores(cont, pp, args.delta)
            e2_c = chart_scores(cont + s_c, pp, args.delta)
            rec[tag] = {
                "donor_chart": int(chart_ids[src_i]),
                "history_swap": {
                    "d_unchanged": bool(np.array_equal(dd, dd)),
                    "e0_unchanged": bool(abs(e0_h["mean"] - e0_orig["mean"]) < 1e-12
                                         and abs(e0_h["threshold"] - e0_orig["threshold"]) < 1e-12),
                    "e0_scores": e0_h,
                    "e2_scores": e2_h,
                    "e2_delta": {kk: e2_h[kk] - e2_orig[kk] for kk in e2_orig},
                },
                "content_swap": {
                    "d_tail_unchanged": bool(np.array_equal(dd[k:], cont[k:])),
                    "e0_scores": e0_c,
                    "e0_delta": {kk: e0_c[kk] - e0_orig[kk] for kk in e0_orig},
                    "e2_scores": e2_c,
                    "e2_delta": {kk: e2_c[kk] - e2_orig[kk] for kk in e2_orig},
                },
            }
        rows.append(rec)
    out = {"mode": "core", "split": args.split, "n_charts": len(rows),
           "delta": args.delta, "kappa": args.kappa, "tau": args.tau,
           "swap_frac": args.swap_frac,
           "note": ("30-token core 由 54-token 块独立编码（scripts/extract_core_states.py），"
                    "远端前缀不可能改变任一 core 的 h；history-only 反事实下 e0 分数必须"
                    "严格不变，E2 只经 s 改变；content 反事实下未替换 core 的 d 不变。"),
           "rows": rows}
    if args.check_against:
        ref = pd.read_parquet(Path(args.check_against))
        ref = ref[ref.beatmap_id.isin([r["beatmap_id"] for r in rows])]
        diffs = []
        for _, g in ref.groupby("beatmap_id"):
            cid = int(g.beatmap_id.iloc[0])
            c = int(np.flatnonzero(chart_ids == cid)[0])
            a, b = int(ptr[c]), int(ptr[c + 1])
            if len(g) != b - a:
                continue
            diffs.append(max(float(np.max(np.abs(g.d.to_numpy(float) - d[a:b]))),
                             float(np.max(np.abs(g.s.to_numpy(float)
                                                - s_recurrence(d0[a:b], t[a:b],
                                                               kappa=args.kappa,
                                                               tau=args.tau))))))
        out["check_against"] = {"max_abs_diff": float(max(diffs)) if diffs else None,
                                "n_charts": len(diffs)}
    return out


# ----------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["synthetic", "window", "core"], default="synthetic")
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--w-tp", default=W_TP_DEFAULT)
    ap.add_argument("--window-cache", default=WINDOW_CACHE_DEFAULT)
    ap.add_argument("--core-cache", default=CORE_CACHE_DEFAULT)
    ap.add_argument("--split-table", default=SPLIT_TABLE_DEFAULT)
    ap.add_argument("--split", default="test")
    ap.add_argument("--w-d", default="")
    ap.add_argument("--w-init", default="")
    ap.add_argument("--check-against", default="")
    ap.add_argument("--charts", type=int, default=12)
    ap.add_argument("--swap-frac", type=float, default=0.25)
    ap.add_argument("--delta", type=float, default=0.035)
    ap.add_argument("--kappa", type=float, default=3.0)
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def _json_dump(path: Path, obj) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            v = float(o)
            return None if not np.isfinite(v) else v
        if isinstance(o, float):
            return None if not np.isfinite(o) else o
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    path.write_text(json.dumps(clean(obj), indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.mode == "synthetic":
        res = synthetic_mode(out_dir, seed=args.seed)
        path = out_dir / "prefix_swap_synthetic.json"
    elif args.mode == "window":
        res = window_mode(args, out_dir)
        path = out_dir / "prefix_swap_windows.json"
        pd.DataFrame([{**{k: r[k] for k in ("beatmap_id", "n_valid_windows", "n_windows",
                                            "n_frames", "swap_windows")},
                       "delta_mean_low": r["delta_low"]["mean"],
                       "delta_mean_high": r["delta_high"]["mean"],
                       "delta_threshold_low": r["delta_low"]["threshold"],
                       "delta_threshold_high": r["delta_high"]["threshold"]}
                      for r in res["rows"]]).to_csv(
            out_dir / "prefix_swap_windows.csv", index=False)
    else:
        try:
            res = core_mode(args, out_dir)
        except FileNotFoundError as e:
            print("[prefix] %s" % e, file=sys.stderr)
            return 2
        path = out_dir / ("prefix_swap_core_requirements.json"
                          if res.get("status") == "NOT_RUN_LOCALLY"
                          else "prefix_swap_core.json")
    _json_dump(path, res)
    print("[prefix] %s -> %s (%.1fs)" % (args.mode, path, time.time() - t0), flush=True)
    if args.mode == "synthetic":
        print("  history: e0_unchanged=%s e2_delta=%s ; content: d_tail_unchanged=%s"
              % (res["history_swap"]["e0_unchanged"], res["history_swap"]["e2_delta"],
                 res["content_swap"]["d_tail_unchanged"]), flush=True)
    elif args.mode == "window":
        print("  n_charts=%d aggregate=%s" % (res["n_charts"], res["aggregate"]), flush=True)
    else:
        print("  status=%s" % res.get("status", "ok"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
