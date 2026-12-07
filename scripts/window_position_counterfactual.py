#!/usr/bin/env python3
"""window_position_counterfactual -- same judgement, different in-window position.

For each sampled 20-token core (0.4 s) the *same absolute tokens* are encoded
three times, at window-start token 0 (H), 390 (M) and 780 (T):

    H: start = a           core local  0..19
    M: start = a - 780     core local 390..409
    T: start = a - 1560    core local 780..799

where a is the even 100 Hz frame of the core's first token.  All three inputs
come from the original chart, use the native 0..799 sinusoidal positions, and
only the core tokens are scored.  Three frozen heads are applied to the same
hidden states: trace_w_init, trace_w_fixedA_0 and w_tp_d100.

Two controls reuse the same forward pass:
  * PE-aligned: full H/M/T windows, but position IDs j + 780 - k, so the core
    always sits at PE 780..799 (uses IDs > 799; max_frames=4096).
  * PE-only: 180 stem tokens (core +/- 80 from the M window), same content and
    mask, core-first PE set to 100 / 390 / 680 (all IDs stay in 0..799).

Outputs (per split) under --out-dir:
  cores_<split>.parquet            one row per core, weighted readouts
  h_mean_<split>_native.npy        (N, 3, 512) weighted core representations
  cores_<split>_pealign.parquet    control subset, same layout
  h_mean_<split>_pealign.npy
  cores_<split>_peonly.parquet
  h_mean_<split>_peonly.npy
  matched_token_scores_<split>.parquet
  manifest.json, qc.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

import step2_chart_encoder as sce  # noqa: E402

HEADS = [
    ("init", "trace_w_init.npy"),
    ("fixA0", "trace_w_fixedA_0.npy"),
    ("final", "w_tp_d100_l0.001.npy"),
]
VIEWS = ("H", "M", "T")
VIEW_K = {"H": 0, "M": 390, "T": 780}
VIEW_OFF = {"H": 0, "M": -780, "T": -1560}
SPLIT_SEED = {"train": 0, "val": 1, "test": 2}
MIN_START = 1560  # T view needs 1560 frames of left context
CORE_TOKENS = 20


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="data2vec_main/configs/audio_style_a20_b.yaml")
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--heads-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-charts", type=int, default=256)
    ap.add_argument("--cores-per-chart", type=int, default=6)
    ap.add_argument("--select", choices=["first", "random"], default="random")
    ap.add_argument("--control-charts", type=int, default=64)
    ap.add_argument("--with-controls", action="store_true")
    ap.add_argument("--with-qc", action="store_true")
    ap.add_argument("--qc-split", default="val")
    ap.add_argument("--qc-charts", type=int, default=4)
    ap.add_argument("--token-cache", default="data/processed/h4c_a20d_token_states")
    ap.add_argument("--window-sec", type=float, default=16.0)
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--sigma-ms", type=float, default=8.0)
    ap.add_argument("--min-valid-sec", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-cores", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=25)
    return ap.parse_args(argv)


# ------------------------------------------------------------------ masses
def build_mass(events, n_frames: int):
    """Absolute-token judgement mass: tap 1.0, hold 0.5 head + 0.5 tail."""
    n_tok = (n_frames + 1) // 2
    p = np.zeros(n_tok + 2, np.float64)
    p_ln = np.zeros(n_tok + 2, np.float64)
    for e in events:
        t = int(e.t) // 2
        if 0 <= t < n_tok:
            if e.end is None:
                p[t] += 1.0
            else:
                p[t] += 0.5
                p_ln[t] += 0.5
        if e.end is not None:
            q = int(e.end) // 2
            if 0 <= q < n_tok:
                p[q] += 0.5
                p_ln[q] += 0.5
    return p, p_ln, n_tok


def chart_candidates(events, n_frames: int, lo: int, hi: int):
    """Grid cores a=40m in [lo, hi] whose 20 tokens carry p>0.

    Returns float64 rows [a, p_mass, ln_mass, n_obj].
    """
    if hi < lo:
        return np.zeros((0, 4), np.float64)
    p, p_ln, _ = build_mass(events, n_frames)
    cp = np.concatenate([[0.0], np.cumsum(p)])
    cl = np.concatenate([[0.0], np.cumsum(p_ln)])
    ev_t = np.fromiter((int(e.t) for e in events), np.int64, len(events))
    m0 = int(np.ceil(lo / 40.0))
    m1 = int(np.floor(hi / 40.0))
    rows = []
    for m in range(m0, m1 + 1):
        a = 40 * m
        t0 = a // 2
        pm = cp[t0 + CORE_TOKENS] - cp[t0]
        if pm <= 0.0:
            continue
        lm = cl[t0 + CORE_TOKENS] - cl[t0]
        nobj = int(np.searchsorted(ev_t, a + 40, "left")
                   - np.searchsorted(ev_t, a, "left"))
        rows.append((float(a), float(pm), float(lm), float(nobj)))
    return np.asarray(rows, np.float64)


def sample_cores(cands: np.ndarray, lo: int, hi: int, k: int, rng) -> list:
    """Six equal time bins over [lo, hi]; one non-overlapping core per bin."""
    if len(cands) == 0:
        return []
    a = cands[:, 0]
    edges = np.linspace(float(lo), float(hi), 7)
    bin_of = np.searchsorted(edges, a, side="left") - 1
    bin_of = np.clip(bin_of, 0, 5)
    nonempty = [b for b in range(6) if np.any(bin_of == b)]
    if k >= 6:
        bins = list(range(6))
    else:
        take = min(int(k), len(nonempty))
        bins = sorted(rng.choice(nonempty, size=take, replace=False).tolist()) if take else []
    picked = []
    for b in bins:
        sub = cands[bin_of == b]
        if len(sub) == 0:
            continue
        keep = np.ones(len(sub), bool)
        for q in picked:
            keep &= np.abs(sub[:, 0] - q[0]) >= 40.0
        sub = sub[keep]
        if len(sub) == 0:
            continue
        picked.append(sub[int(rng.integers(len(sub)))])
    return picked


# ---------------------------------------------------------------- forwards
@torch.inference_mode()
def encode_native(model, x: torch.Tensor) -> torch.Tensor:
    b, _, t_in = x.shape
    t_out = (t_in + 1) // 2
    valid = torch.ones(b, t_out, dtype=torch.bool, device=x.device)
    out, _ = model.forward_student(x, valid, None)
    return torch.nan_to_num(out.float(), nan=0.0, posinf=1e4, neginf=-1e4)


@torch.inference_mode()
def encode_pe(model, stem: torch.Tensor, pe_ids: torch.Tensor) -> torch.Tensor:
    pe = model.pos.pe[0].to(dtype=stem.dtype)
    f = stem + pe[pe_ids]
    pad = torch.zeros(f.shape[0], f.shape[1], dtype=torch.bool, device=f.device)
    out, _ = model.student(f, key_padding_mask=pad)
    return torch.nan_to_num(out.float(), nan=0.0, posinf=1e4, neginf=-1e4)


@torch.inference_mode()
def encode_short(model, f: torch.Tensor) -> torch.Tensor:
    pad = torch.zeros(f.shape[0], f.shape[1], dtype=torch.bool, device=f.device)
    out, _ = model.student(f, key_padding_mask=pad)
    return torch.nan_to_num(out.float(), nan=0.0, posinf=1e4, neginf=-1e4)


# ------------------------------------------------------------------ heads
def load_heads(heads_dir: Path, dim: int = 512):
    heads = {}
    meta = {}
    for name, fn in HEADS:
        path = heads_dir / fn
        w = np.load(path).astype(np.float64)
        if w.shape != (dim,):
            raise SystemExit("%s: expected (%d,), got %s" % (path, dim, w.shape))
        if not np.isfinite(w).all():
            raise SystemExit("%s: non-finite weights" % path)
        heads[name] = w
        meta[name] = {"file": str(path), "sha256": sce.sha256_file(path),
                      "l2": float(np.linalg.norm(w))}
    return heads, meta


def chart_pool(df, split_col, split, cache, n_charts, select, seed, window_frames,
               frame_hz):
    ids = sorted(df[df[split_col] == split].beatmap_id.unique().tolist())
    lo = MIN_START
    selected, cand, eligible = [], {}, []
    scanned = 0
    for cid in ids:
        if select == "first" and len(selected) >= n_charts:
            break
        events, nf = cache.get(int(cid))
        scanned += 1
        hi = int(nf) - window_frames
        if hi < lo or not events:
            continue
        c = chart_candidates(events, int(nf), lo, hi)
        if len(c) == 0:
            continue
        eligible.append(int(cid))
        cand[int(cid)] = c
        if select == "first":
            selected.append(int(cid))
    if select == "random":
        rng = np.random.default_rng([seed, SPLIT_SEED.get(split, 0)])
        perm = rng.permutation(len(eligible))
        take = min(int(n_charts), len(eligible))
        selected = sorted(eligible[i] for i in perm[:take])
    stats = {
        "n_charts_in_split": int(len(ids)),
        "n_scanned": int(scanned),
        "n_eligible": int(len(eligible)),
        "n_sampled": int(len(selected)),
        "min_frames_required": int(MIN_START + window_frames),
        "frame_hz": int(frame_hz),
    }
    return selected, cand, stats


# ------------------------------------------------------------------- split
def process_split(model, cache, df, split, cand, args, heads, device, out_dir,
                  manifest):
    t0 = time.time()
    window_frames = int(round(args.window_sec * args.frame_hz))
    ids = sorted(int(c) for c in cand if int(c) in set(
        df[df[args.split_col] == split].beatmap_id.astype(int)))
    # cand may contain every eligible chart; keep the sampled order
    ids = [int(c) for c in ids]
    sampled = set(int(c) for c in manifest["splits"][split]["chart_ids"])
    ids = [c for c in ids if c in sampled]
    ctrl_ids = manifest["splits"][split].get("control_chart_ids", [])
    ctrl_set = set(int(c) for c in ctrl_ids)

    rows_native, rows_pe, rows_po, rows_tok = [], [], [], []
    h_native, h_pe, h_po = [], [], []
    miss_bins = 0
    n_cores = 0
    for ci, cid in enumerate(ids):
        events, nf = cache.get(cid)
        lo, hi = MIN_START, int(nf) - window_frames
        rng = np.random.default_rng([args.seed, cid])
        cores = sample_cores(cand[cid], lo, hi, args.cores_per_chart, rng)
        if not cores:
            continue
        miss_bins += max(0, int(args.cores_per_chart) - len(cores))
        starts = []
        for row in cores:
            a = int(row[0])
            starts += [a + VIEW_OFF[v] for v in VIEWS]
        if min(starts) < 0:
            raise RuntimeError("chart %d: negative window start" % cid)
        x, valid = cache.build(cid, starts)
        if not np.all(valid == window_frames):
            raise RuntimeError("chart %d: incomplete window %s" % (cid, valid))
        x_t = torch.from_numpy(x).to(device)
        out = encode_native(model, x_t).cpu().numpy()
        is_ctrl = cid in ctrl_set
        if is_ctrl:
            stem = model.conv(x_t)
            bases = []
            for _ in cores:
                for v in VIEWS:
                    bases.append(780 - VIEW_K[v])
            pe_ids = (torch.arange(800, device=device)[None, :]
                      + torch.tensor(bases, device=device, dtype=torch.long)[:, None])
            out_pe = encode_pe(model, stem, pe_ids).cpu().numpy()
            m_idx = torch.tensor([3 * j + 1 for j in range(len(cores))],
                                 device=device, dtype=torch.long)
            short = stem[m_idx][:, 310:490, :]  # core +/- 80
            short3 = short.repeat_interleave(3, dim=0)
            base_pe = torch.tensor([20, 310, 600], device=device,
                                   dtype=torch.long).repeat(len(cores))
            ids_pe = (base_pe[:, None]
                      + torch.arange(180, device=device)[None, :])
            out_short = encode_short(model, short3 + model.pos.pe[0][ids_pe])
            out_short = out_short.cpu().numpy()
        else:
            out_pe = out_short = None

        p, p_ln, _ = build_mass(events, int(nf))
        for j, row in enumerate(cores):
            a, pm, lm, nobj = int(row[0]), float(row[1]), float(row[2]), int(row[3])
            t0_tok = a // 2
            p_core = p[t0_tok:t0_tok + CORE_TOKENS]
            pos = np.flatnonzero(p_core > 0)
            if len(pos) == 0:
                continue
            pv = p_core[pos]
            psum = float(pv.sum())
            key = "%s:%d" % (cid, j)
            base_row = {
                "split": split, "beatmap_id": cid, "core_idx": j,
                "core_key": key, "abs_token0": t0_tok, "a_frame": a,
                "t_sec": a / float(args.frame_hz), "n_frames": int(nf),
                "p_mass": pm, "ln_mass": lm, "ln_share": (lm / pm if pm else 0.0),
                "n_obj": nobj, "n_tokens_p": int(len(pos)),
            }
            row_n = dict(base_row)
            row_p = dict(base_row)
            row_o = dict(base_row)
            h_vals = {}
            for vi, v in enumerate(VIEWS):
                k = VIEW_K[v]
                h_core = out[3 * j + vi, k:k + CORE_TOKENS, :].astype(np.float64)
                hbar = (h_core[pos] * pv[:, None]).sum(0) / psum
                h_vals[v] = hbar
                for name, w in heads.items():
                    row_n["d_%s_%s" % (name, v)] = float(hbar @ w)
            # H edge robustness: drop local token 0 (and 0,1)
            for tag, drop in (("ex0", 1), ("ex01", 2)):
                sel = pos[pos >= drop]
                for name, w in heads.items():
                    if len(sel) == 0:
                        row_n["d_%s_H_%s" % (name, tag)] = float("nan")
                    else:
                        pv2 = p_core[sel]
                        hbar2 = (out[3 * j, sel, :].astype(np.float64)
                                 * pv2[:, None]).sum(0) / float(pv2.sum())
                        row_n["d_%s_H_%s" % (name, tag)] = float(hbar2 @ w)
            rows_native.append(row_n)
            h_native.append(np.stack([h_vals[v] for v in VIEWS]).astype(np.float32))
            for name, w in heads.items():
                for vi, v in enumerate(VIEWS):
                    d = (out[3 * j + vi, VIEW_K[v] + pos, :].astype(np.float64)
                         @ w)
                    for q, lt in enumerate(pos):
                        rows_tok.append({
                            "split": split, "beatmap_id": cid, "core_key": key,
                            "core_idx": j, "variant": "native", "view": v,
                            "head": name, "pos_in_core": int(lt),
                            "local_token": int(VIEW_K[v] + lt),
                            "abs_token": int(t0_tok + lt),
                            "p_i": float(p_core[lt]), "d_i": float(d[q]),
                        })
            if is_ctrl:
                hp = {}
                for vi, v in enumerate(VIEWS):
                    k = VIEW_K[v]
                    h_core = out_pe[3 * j + vi, k:k + CORE_TOKENS, :].astype(np.float64)
                    hbar = (h_core[pos] * pv[:, None]).sum(0) / psum
                    hp[v] = hbar
                    for name, w in heads.items():
                        row_p["d_%s_%s" % (name, v)] = float(hbar @ w)
                rows_pe.append(row_p)
                h_pe.append(np.stack([hp[v] for v in VIEWS]).astype(np.float32))
                ho = {}
                for pi, pv_name in enumerate(("P100", "P390", "P680")):
                    h_core = out_short[3 * j + pi, 80:100, :].astype(np.float64)
                    hbar = (h_core[pos] * pv[:, None]).sum(0) / psum
                    ho[pv_name] = hbar
                    for name, w in heads.items():
                        row_o["d_%s_%s" % (name, pv_name)] = float(hbar @ w)
                rows_po.append(row_o)
                h_po.append(np.stack([ho[v] for v in ("P100", "P390", "P680")]).astype(np.float32))
                for name, w in heads.items():
                    for pi, pv_name in enumerate(("P100", "P390", "P680")):
                        d = (out_short[3 * j + pi, 80 + pos, :].astype(np.float64) @ w)
                        for q, lt in enumerate(pos):
                            rows_tok.append({
                                "split": split, "beatmap_id": cid, "core_key": key,
                                "core_idx": j, "variant": "peonly",
                                "view": pv_name, "head": name,
                                "pos_in_core": int(lt), "local_token": int(lt),
                                "abs_token": int(t0_tok + lt),
                                "p_i": float(p_core[lt]), "d_i": float(d[q]),
                            })
            n_cores += 1
        if args.log_every and ((ci + 1) % args.log_every == 0 or ci + 1 == len(ids)):
            print("[wpc] %s %d/%d charts cores=%d %.1fs"
                  % (split, ci + 1, len(ids), n_cores, time.time() - t0), flush=True)

    def save(name, rows, hlist, suffix=""):
        if rows:
            df_out = pd.DataFrame(rows)
        else:
            df_out = pd.DataFrame(columns=["split", "beatmap_id", "core_idx",
                                           "core_key"])
        df_out.to_parquet(out_dir / ("cores_%s%s.parquet" % (split, suffix)), index=False)
        if hlist:
            np.save(out_dir / ("h_mean_%s_%s.npy" % (split, name)),
                    np.stack(hlist).astype(np.float32))
        else:
            np.save(out_dir / ("h_mean_%s_%s.npy" % (split, name)),
                    np.zeros((0, 3, 512), np.float32))
        return int(len(df_out))

    n_native = save("native", rows_native, h_native)
    n_pe = save("pealign", rows_pe, h_pe, "_pealign")
    n_po = save("peonly", rows_po, h_po, "_peonly")
    if rows_tok:
        tok = pd.DataFrame(rows_tok)
    else:
        tok = pd.DataFrame(columns=["split", "beatmap_id", "core_key", "core_idx",
                                    "variant", "view", "head", "pos_in_core",
                                    "local_token", "abs_token", "p_i", "d_i"])
    tok.to_parquet(out_dir / ("matched_token_scores_%s.parquet" % split), index=False)
    meta = {
        "n_charts_used": int(len(ids)),
        "n_cores": int(n_native),
        "n_control_charts": int(len(ctrl_ids)),
        "n_control_cores": int(n_pe),
        "n_peonly_cores": int(n_po),
        "n_token_rows": int(len(tok)),
        "missing_bins": int(miss_bins),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    if rows_native:
        nf = np.array([r_["n_frames"] for r_ in rows_native], np.float64)
        pm = np.array([r_["p_mass"] for r_ in rows_native], np.float64)
        npc = np.array([r_["n_tokens_p"] for r_ in rows_native], np.float64)
        meta["n_frames_p50"] = float(np.percentile(nf, 50))
        meta["n_frames_p90"] = float(np.percentile(nf, 90))
        meta["p_mass_mean"] = float(pm.mean())
        meta["p_mass_p50"] = float(np.percentile(pm, 50))
        meta["n_tokens_p_mean"] = float(npc.mean())
        meta["frac_single_token_core"] = float((npc == 1).mean())
    manifest["splits"][split].update(meta)
    return meta


# ---------------------------------------------------------------------- qc
@torch.inference_mode()
def run_qc(model, cache, args, device):
    root = Path(args.token_cache) / args.qc_split
    idx_path = root / "index.parquet"
    h_path = root / "h.bin"
    man_path = root / "manifest.json"
    if not (idx_path.exists() and h_path.exists()):
        return {"status": "missing_cache", "root": str(root)}
    idx = pd.read_parquet(idx_path)
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    dtype = np.float16 if man.get("dtype", "fp16") == "fp16" else np.float32
    hm = np.memmap(h_path, dtype=dtype, mode="r").reshape(-1, int(model.dim))
    window_frames = int(round(args.window_sec * args.frame_hz))
    charts = []
    for c in sorted(int(x) for x in idx.beatmap_id.unique()):
        _, nf = cache.get(c)
        if int(nf) >= window_frames:
            charts.append(c)
        if len(charts) >= args.qc_charts:
            break
    diffs, coss, pdiffs = [], [], []
    n_windows = 0
    for cid in charts:
        sub = idx[idx.beatmap_id == cid]
        for w in sorted(int(x) for x in sub.window_idx.unique())[:3]:
            start = 1600 * w
            events, nf = cache.get(cid)
            if start + window_frames > nf:
                continue
            x, valid = cache.build(cid, [start])
            if int(valid[0]) != window_frames:
                continue
            out = encode_native(model, torch.from_numpy(x).to(device))[0].cpu().numpy()
            r = sub[sub.window_idx == w]
            tok = r.token_idx.to_numpy(np.int64)
            off = r.offset.to_numpy(np.int64)
            hc = np.asarray(hm[off], np.float32)
            hn = out[tok]
            diff = np.abs(hn - hc)
            diffs.append(diff.ravel())
            den = np.linalg.norm(hn, axis=1) * np.linalg.norm(hc, axis=1)
            coss.append(((hn * hc).sum(1) / np.maximum(den, 1e-12)))
            p, _, n_tok = build_mass(events, nf)
            abs_tok = 800 * w + tok
            pdiffs.append(np.abs(p[abs_tok] - r.p_i.to_numpy(np.float64)))
            n_windows += 1
    if not diffs:
        return {"status": "no_windows"}
    d = np.concatenate(diffs)
    c = np.concatenate(coss)
    pd_ = np.concatenate(pdiffs)
    return {
        "status": "ok", "split": args.qc_split, "charts": charts,
        "n_windows": int(n_windows), "n_tokens": int(len(d)),
        "cache_dtype": str(np.dtype(dtype)),
        "abs_diff_max": float(d.max()), "abs_diff_mean": float(d.mean()),
        "abs_diff_p99": float(np.percentile(d, 99)),
        "cos_min": float(c.min()), "cos_mean": float(c.mean()),
        "p_i_max_abs_diff": float(pd_.max()),
    }


# -------------------------------------------------------------------- main
def main(argv=None) -> int:
    args = parse_args(argv)
    sce.set_deterministic(args.seed)
    device = sce.resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    heads_dir = Path(args.heads_dir)

    enc_args = SimpleNamespace(
        config=args.config, ckpt=args.ckpt, window_sec=args.window_sec,
        frame_hz=args.frame_hz, sigma_ms=args.sigma_ms, init="d2v",
        freeze="all", unfreeze_blocks=0, expand_channels=False,
        min_valid_sec=args.min_valid_sec, device=args.device,
    )
    model, dim, spec, cfg = sce.load_encoder(enc_args, device)
    heads, head_meta = load_heads(heads_dir, int(dim))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    window_frames = int(round(args.window_sec * args.frame_hz))

    df = pd.read_parquet(args.split_table)
    store = sce.ChartStore(args.osu_dir,
                           ids=sorted(df.beatmap_id.unique().tolist()))
    df = df[df.beatmap_id.isin(set(store.ids))].copy()
    cache = sce.ChartCache(store, args.frame_hz, window_frames, args.sigma_ms,
                           int(round(args.min_valid_sec * args.frame_hz)), spec=spec)

    man_path = out_dir / "manifest.json"
    manifest = {}
    if man_path.exists():
        try:
            manifest = json.loads(man_path.read_text())
        except Exception:
            manifest = {}
    manifest.setdefault("splits", {})
    manifest.update({
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": sce.sha256_file(Path(args.ckpt)),
        "config": str(args.config), "dim": int(dim),
        "n_channels": int(spec.n_channels),
        "window_sec": float(args.window_sec), "frame_hz": int(args.frame_hz),
        "sigma_ms": float(args.sigma_ms), "core_tokens": int(CORE_TOKENS),
        "views": {v: {"local_token": VIEW_K[v], "start_offset": VIEW_OFF[v]}
                  for v in VIEWS},
        "heads": head_meta,
        "args": vars(args),
        "git_rev": sce.git_rev(ROOT),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "torch": torch.__version__,
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(0)
                        if device.type == "cuda" else "cpu"),
    })

    if args.with_qc:
        t = time.time()
        qc = run_qc(model, cache, args, device)
        qc["elapsed_sec"] = round(time.time() - t, 1)
        (out_dir / "qc.json").write_text(
            json.dumps(qc, indent=1, ensure_ascii=False) + "\n")
        manifest["qc"] = qc
        print("[wpc] qc %s" % json.dumps(qc), flush=True)

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        ids, cand, stats = chart_pool(
            df, args.split_col, split, cache, args.n_charts, args.select,
            args.seed, window_frames, args.frame_hz)
        if not ids:
            print("[wpc] split=%s no eligible charts" % split, flush=True)
            continue
        ctrl = []
        if args.with_controls:
            rng = np.random.default_rng([args.seed, SPLIT_SEED.get(split, 0), 64])
            perm = rng.permutation(len(ids))
            ctrl = sorted(ids[i] for i in perm[: min(args.control_charts, len(ids))])
        stats["chart_ids"] = ids
        stats["control_chart_ids"] = ctrl
        manifest["splits"][split] = stats
        print("[wpc] split=%s eligible=%d sampled=%d controls=%d"
              % (split, stats["n_eligible"], len(ids), len(ctrl)), flush=True)
        meta = process_split(model, cache, df, split, cand, args, heads, device,
                             out_dir, manifest)
        print("[wpc] split=%s done %s" % (split, json.dumps(meta)), flush=True)

    man_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    print("[wpc] manifest -> %s" % man_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
