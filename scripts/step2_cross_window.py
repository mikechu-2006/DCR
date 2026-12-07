#!/usr/bin/env python3
"""step2_cross_window -- hierarchical chart encoder for the H4c rank task.

Level 1 is the existing a20d audio-style window encoder (16 s / 100 Hz / 20 ch)
and gives one 512-d vector per window.  Level 2 is a 2-layer cross-window
Transformer over those window vectors (see d2v_main/cross_window.py); the chart
vector is its [CLS] output instead of the valid-frame-weighted mean.  An optional
EXT token + head skip carries the five external difficulty scalars end to end.

Two level-1 modes (plan B, Stage 1 vs Stage 2):

  --level1 ft      level 1 is in the graph and fine-tuned with --freeze topk
                   --unfreeze-blocks 4, exactly like the C/D arms.  K=4 random
                   windows per chart in training, up to 24 aligned windows at
                   evaluation.
  --level1 frozen  level 1 is the frozen encoder and its window vectors come from
                   a Stage-0 cache (scripts/precompute_window_vectors.py).  The
                   B0 pilot trains only level 2 + head on all <=24 windows.

Everything else (split, windows, player-pair sampling, BT loss, beta-free
calibration, export format) is shared with scripts/step2_chart_encoder.py, which
is imported rather than copied so the two arms cannot drift apart.

Examples
--------
Stage 1 pilot (frozen level 1, 24 windows):
    python scripts/step2_cross_window.py --task rank --level1 frozen \
        --window-cache data/processed/h4c_a20d_window_vectors \
        --config data2vec_main/configs/audio_style_a20_b.yaml \
        --split-table data/processed/step1_h4c_s1.parquet \
        --pair-views 1000000 --out-dir runs/.../B0/s1

Stage 2 B / B+EXT: same command with --level1 ft --ckpt <a20d last.pt> and the
b or b_ext config.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

import step2_chart_encoder as sce  # noqa: E402
from d2v_main.checkpoint import load_module_state, load_model_state_expanded  # noqa: E402
from d2v_main.cross_window import CrossWindowEncoder  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from d2v_main.window_cache import WindowVectorStore  # noqa: E402

EXT5 = ["msd", "sunny", "log_n", "od", "log_len"]
DEFAULT_CROSS = {"layers": 2, "heads": 8, "ff_mult": 4, "dropout": 0.1,
                 "max_windows": 24, "ext": "none", "ext_indicator": True,
                 "residual": False}


# --------------------------------------------------------------------- config
def resolve_cross_cfg(cfg: dict, args=None) -> dict:
    """Read cross_window from the YAML, apply CLI overrides, validate."""
    cross = dict(DEFAULT_CROSS)
    raw = cfg.get("cross_window") or {}
    for k in list(DEFAULT_CROSS):
        if k in raw and raw[k] is not None:
            cross[k] = raw[k]
    if args is not None:
        if getattr(args, "cross_layers", None):
            cross["layers"] = int(args.cross_layers)
        if getattr(args, "cross_heads", None):
            cross["heads"] = int(args.cross_heads)
        if getattr(args, "cross_ff_mult", None):
            cross["ff_mult"] = int(args.cross_ff_mult)
        if getattr(args, "cross_dropout", None) is not None:
            cross["dropout"] = float(args.cross_dropout)
        if getattr(args, "ext", "auto") in ("none", "token"):
            cross["ext"] = args.ext
        if getattr(args, "ext_indicator", None) is not None:
            cross["ext_indicator"] = bool(args.ext_indicator)
        if getattr(args, "cross_residual", None) is not None:
            cross["residual"] = bool(args.cross_residual)
        if getattr(args, "max_windows", None):
            cross["max_windows"] = int(args.max_windows)
    cross["layers"] = int(cross["layers"])
    cross["heads"] = int(cross["heads"])
    cross["ff_mult"] = int(cross["ff_mult"])
    cross["dropout"] = float(cross["dropout"])
    cross["max_windows"] = int(cross["max_windows"])
    cross["ext"] = str(cross["ext"])
    if cross["ext"] not in ("none", "token"):
        raise SystemExit("cross_window.ext must be none or token, got %r" % cross["ext"])
    cross["ext_indicator"] = bool(cross["ext_indicator"])
    cross["residual"] = bool(cross["residual"])
    cross["ext_names"] = list(EXT5)
    cross["ext_dim"] = 0 if cross["ext"] == "none" else len(EXT5) + (1 if cross["ext_indicator"] else 0)
    if cross["layers"] < 1:
        raise SystemExit("cross_window.layers must be >= 1")
    if cross["max_windows"] < 1:
        raise SystemExit("cross_window.max_windows must be >= 1")
    return cross


# ------------------------------------------------------------------ ext5 data
def load_ext_raw(chart_ids, signals: Path, meta: Path) -> np.ndarray:
    """(M, 5) raw ext5 for the given chart ids, NaN where missing.

    Same feature definitions as the D_ext5 post-hoc stack (scripts/add_external_arms.py
    EXTSETS["ext5"]): msd_overall, sunny_star, log(1+n_notes), od, log(hit_length s).
    """
    chart_ids = np.asarray(chart_ids, dtype=np.int64)
    sig = pd.read_parquet(signals, columns=["beatmap_id", "msd_overall", "sunny_star",
                                            "od", "n_notes"])
    sig = sig.drop_duplicates("beatmap_id").set_index("beatmap_id")
    met = pd.read_csv(meta, usecols=["beatmap_id", "hit_length"])
    met = met.drop_duplicates("beatmap_id").set_index("beatmap_id")
    frame = pd.DataFrame({"beatmap_id": chart_ids})
    s = sig.reindex(chart_ids)
    m = met.reindex(chart_ids)
    out = np.full((len(chart_ids), len(EXT5)), np.nan, np.float32)
    out[:, 0] = s["msd_overall"].to_numpy(np.float64)
    out[:, 1] = s["sunny_star"].to_numpy(np.float64)
    with np.errstate(invalid="ignore"):
        out[:, 2] = np.log1p(s["n_notes"].to_numpy(np.float64))
        out[:, 3] = s["od"].to_numpy(np.float64)
        out[:, 4] = np.log(m["hit_length"].to_numpy(np.float64))
    del frame
    return out


def fit_ext_stats(raw: np.ndarray, rows: np.ndarray, indicator: bool) -> dict:
    """Train-chart z-score statistics.  rows indexes the charts used for the fit."""
    fit = raw[rows]
    mu = np.nanmean(fit, axis=0)
    sd = np.nanstd(fit, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    covered = np.isfinite(fit).all(axis=1)
    return {"names": list(EXT5), "mu": mu.astype(float).tolist(),
            "sd": sd.astype(float).tolist(), "indicator": bool(indicator),
            "fit_split": "train", "fit_charts": int(len(rows)),
            "train_coverage": float(covered.mean()) if len(rows) else 0.0}


def apply_ext(raw: np.ndarray, stats: dict) -> np.ndarray:
    """(M, 5) raw -> (M, ext_dim) z-scored with NaN filled by the train mean."""
    mu = np.asarray(stats["mu"], np.float64)
    sd = np.asarray(stats["sd"], np.float64)
    z = (raw.astype(np.float64) - mu) / sd
    missing = ~np.isfinite(z).all(axis=1)
    z = np.where(np.isfinite(z), z, 0.0)
    if stats.get("indicator"):
        z = np.concatenate([z, missing[:, None].astype(np.float64)], axis=1)
    return z.astype(np.float32)


# ----------------------------------------------------------------- context
@dataclass
class Context:
    mode: str                     # "ft" | "frozen"
    dim: int
    window_frames: int
    max_windows: int
    windows_per_chart: int
    level1: Data2VecModel | None = None
    cache: object | None = None
    store: WindowVectorStore | None = None
    ext_map: dict | None = None
    ext_dim: int = 0
    ext_stats: dict | None = None
    channels: dict | None = None
    level2: str = "cross"

    def has(self, chart_id) -> bool:
        if self.mode == "frozen":
            return int(chart_id) in self.store
        return True


# -------------------------------------------------------------- batch building
def window_batch(chart_ids, ctx: Context, rng=None) -> dict:
    """Padded level-2 input for a list of charts.

    frozen: (B, W) tensors straight from the Stage-0 cache.
    ft    : flat piano-roll windows; the pad/unpack happens after level 1.
    """
    counts = []
    if ctx.mode == "frozen":
        hs, ms, ps = [], [], []
        for c in chart_ids:
            h, valid, _, _ = ctx.store.get(c)
            n = int(h.shape[0])
            hs.append(torch.from_numpy(np.ascontiguousarray(h)))
            ms.append(torch.from_numpy(np.ascontiguousarray(valid)))
            ps.append(torch.arange(n, dtype=torch.long))
            counts.append(n)
        w = max(counts)
        h_t = torch.zeros(len(chart_ids), w, ctx.dim)
        m_t = torch.zeros(len(chart_ids), w, dtype=torch.bool)
        p_t = torch.zeros(len(chart_ids), w, dtype=torch.long)
        for i, (hh, mm, pp) in enumerate(zip(hs, ms, ps)):
            n = int(pp.numel())
            h_t[i, :n] = hh
            m_t[i, :n] = mm
            p_t[i, :n] = pp
        return {"h": h_t, "mask": m_t, "win_pos": p_t, "counts": counts}

    xs, vs, pos = [], [], []
    for c in chart_ids:
        _, n_frames = ctx.cache.get(c)
        if rng is None:
            starts = sce.window_starts(n_frames, ctx.window_frames)[:ctx.max_windows]
            if not starts:
                starts = [0]
        else:
            hi = max(1, n_frames - ctx.window_frames)
            starts = [int(rng.integers(0, hi + 1))
                      for _ in range(ctx.windows_per_chart)]
        x, v = ctx.cache.build(c, starts)
        xs.append(x)
        vs.append(v)
        counts.append(len(starts))
        pos.append(np.array([min(int(s) // ctx.window_frames, ctx.max_windows - 1)
                             for s in starts], np.int64))
    return {"x": torch.from_numpy(np.concatenate(xs, 0)),
            "valid": torch.from_numpy(np.concatenate(vs, 0)),
            "win_pos_flat": torch.from_numpy(np.concatenate(pos)),
            "counts": counts}


def build_batch(rows, ctx: Context, rng) -> dict:
    """One training batch: player rows -> padded windows + within-player pairs."""
    chart_ids = sorted({int(r["chart"]) for r in rows})
    cpos = {c: i for i, c in enumerate(chart_ids)}
    win = window_batch(chart_ids, ctx, rng)
    batch = {"chart_ids": chart_ids, "cpos": cpos, "n_charts": len(chart_ids),
             "n_rows": len(rows)}
    batch.update(win)

    pi_row, pj_row, py = sce.pair_targets(rows)
    row_chart = torch.tensor([cpos[int(r["chart"])] for r in rows], dtype=torch.long)
    pi = row_chart[pi_row] if pi_row.numel() else pi_row
    pj = row_chart[pj_row] if pj_row.numel() else pj_row
    keep = pi != pj
    batch.update({"pair_i": pi[keep], "pair_j": pj[keep], "pair_y": py[keep],
                  "row_chart": row_chart,
                  "row_loss": torch.tensor([float(r["loss"]) for r in rows],
                                           dtype=torch.float32)})
    if ctx.ext_dim:
        batch["ext"] = torch.from_numpy(
            np.stack([ctx.ext_map[c] for c in chart_ids]))
    return batch


def eval_batch(chart_ids, ctx: Context) -> dict:
    win = window_batch(list(chart_ids), ctx, None)
    batch = {"chart_ids": list(chart_ids), "n_charts": len(chart_ids),
             "n_rows": 0, "counts": win["counts"]}
    batch.update(win)
    if ctx.ext_dim:
        batch["ext"] = torch.from_numpy(
            np.stack([ctx.ext_map[c] for c in chart_ids]))
    return batch


# ---------------------------------------------------------------- forward pass
def level1_window_vectors(level1, x, valid):
    """(nw, C, T), (nw,) -> (nw, dim) window vectors + the token validity mask."""
    t_out = (x.size(2) + 1) // 2
    vo = (valid + 1) // 2
    vm = torch.arange(t_out, device=x.device)[None, :] < vo[:, None]
    out, _ = level1.forward_student(x, vm, None)
    out = torch.nan_to_num(out.float(), nan=0.0, posinf=1e4, neginf=-1e4)
    w = vm.float().unsqueeze(-1)
    win_vec = (out * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
    return win_vec, vo


def encode_cross(ctx: Context, cross: CrossWindowEncoder, head: nn.Module,
                 batch: dict):
    """batch -> (d, z, c).  d is indexable by chart position (pair_i/pair_j)."""
    n_charts = int(batch["n_charts"])
    if ctx.mode == "frozen":
        h = batch["h"]
        mask = batch["mask"]
        win_pos = batch["win_pos"]
    else:
        win_vec, vo = level1_window_vectors(ctx.level1, batch["x"], batch["valid"])
        counts = batch["counts"]
        w = max(counts)
        h = torch.zeros(n_charts, w, ctx.dim, device=win_vec.device,
                        dtype=win_vec.dtype)
        mask = torch.zeros(n_charts, w, dtype=torch.bool, device=win_vec.device)
        win_pos = torch.zeros(n_charts, w, dtype=torch.long, device=win_vec.device)
        off = 0
        for i, n in enumerate(counts):
            n = int(n)
            h[i, :n] = win_vec[off:off + n]
            mask[i, :n] = vo[off:off + n] > 0
            win_pos[i, :n] = batch["win_pos_flat"][off:off + n]
            off += n
    if ctx.level2 == "mean":
        # Control arm: the same frozen/fine-tuned level-1 window vectors, combined
        # by the valid-window-weighted mean used by the C/D arms (no level 2).
        w = mask.to(h.dtype).unsqueeze(-1)
        vec = (h * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        z = F.normalize(vec, dim=-1)
        return head(z), z, vec
    c, skip = cross(h, mask, win_pos, batch.get("ext"))
    z = F.normalize(c, dim=-1)
    d = head(z)
    if skip is not None:
        d = d + skip
    return d, z, c


# ------------------------------------------------------------------- modelling
def build_modules(ctx: Context, cross_cfg: dict, hid: int, dropout: float,
                  device):
    if ctx.level2 == "mean":
        head = sce.ChartHead(ctx.dim, hid, dropout).to(device)
        return None, head
    cross = CrossWindowEncoder(
        dim=ctx.dim, layers=cross_cfg["layers"], heads=cross_cfg["heads"],
        ff_mult=cross_cfg["ff_mult"], dropout=cross_cfg["dropout"],
        max_windows=cross_cfg["max_windows"], ext_dim=cross_cfg["ext_dim"],
        residual=bool(cross_cfg.get("residual", False))).to(device)
    head = sce.ChartHead(ctx.dim, hid, dropout).to(device)
    return cross, head


def init_level2_from(cross, head, path, device) -> dict:
    """Initialise level 2 + head from an earlier hierarchical checkpoint.

    Plan section 6.1: B and B+EXT both start from the a20d level-1 checkpoint and
    the Stage-1 B0 level-2 state, so the only difference between the two arms is
    the EXT token + skip (and neither arm burns views on a cold level 2).  B+EXT
    has extra ext_proj / ext_skip tensors that have no counterpart in B0, so this
    is a filtered load: every shape-compatible tensor is taken, the rest keeps
    its fresh init.
    """
    p = Path(path)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if ck.get("arch") != "hierarchical_cross_window":
        raise SystemExit("%s: not a hierarchical checkpoint" % p)
    state = ck.get("cross") or {}
    own = cross.state_dict()
    keep = {k: v for k, v in state.items()
            if k in own and tuple(own[k].shape) == tuple(v.shape)}
    fresh = sorted(k for k in own if k not in keep)
    cross.load_state_dict(keep, strict=False)
    head_loaded = False
    if ck.get("head") is not None:
        load_module_state(head, ck["head"], "head")
        head_loaded = True
    cross.to(device)
    print("[cross] level2 init from %s: loaded %d/%d tensors, fresh=%s, head=%s"
          % (p, len(keep), len(own), fresh, head_loaded), flush=True)
    if not keep:
        raise SystemExit("%s: no compatible level-2 tensor" % p)
    return {"init_cross": str(p), "init_cross_sha256": sce.sha256_file(p),
            "init_cross_step": ck.get("step"),
            "init_cross_pair_views": ck.get("pair_views"),
            "init_cross_loaded_tensors": len(keep),
            "init_cross_fresh_tensors": fresh}


def make_optimizer(ctx: Context, cross, head, args):
    groups = []
    if ctx.mode == "ft":
        enc = [p for p in ctx.level1.parameters() if p.requires_grad]
        if enc:
            groups.append({"params": enc, "lr": args.lr_encoder,
                           "weight_decay": args.wd_encoder})
    new = list(head.parameters()) + (list(cross.parameters()) if cross is not None else [])
    groups.append({"params": new, "lr": args.lr_head, "weight_decay": args.wd_head})
    return torch.optim.AdamW(groups)


def build_context(args, cross_cfg: dict, device) -> Context:
    """Level 1 + (optional) Stage-0 cache + ext5 table."""
    dim = int(cross_cfg["dim"])
    window_frames = int(round(args.window_sec * args.frame_hz))
    exts = {}
    ext_stats = getattr(args, "ext_stats", None)
    level1 = None
    cache = None
    store = None

    if args.level1 == "ft":
        if not args.ckpt:
            raise SystemExit("--level1 ft requires --ckpt (a20d pretrained)")
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = sce.resolve_cfg(args, ckpt)
        if int(cfg["model"]["dim"]) != dim:
            raise SystemExit("cfg model.dim=%s != cross dim=%d"
                             % (cfg["model"]["dim"], dim))
        level1 = Data2VecModel(cfg)
        info = load_model_state_expanded(level1, ckpt, expand=False)
        level1.to(device)
        trainable = sce.set_trainable(level1, args.freeze, args.unfreeze_blocks)
        print("[cross] level1=ft init=%s freeze=%s k=%d trainable=%s"
              % (args.ckpt, args.freeze, args.unfreeze_blocks,
                 format(sum(p.numel() for p in trainable), ",")), flush=True)
        print("[cross] level1 channels old=%s new=%s"
              % (info["old_in"], info["new_in"]), flush=True)
        attrspec = sce.ChannelSpec.from_config(cfg)
    else:
        if not args.window_cache:
            raise SystemExit("--level1 frozen requires --window-cache")
        attrspec = None

    df = pd.read_parquet(args.split_table)
    if args.split_col not in df.columns:
        raise SystemExit("%s: no %s column" % (args.split_table, args.split_col))
    store_ids = set()
    if args.level1 == "ft":
        chart_store = sce.ChartStore(args.osu_dir,
                                     ids=sorted(df.beatmap_id.unique().tolist()))
        store_ids = set(chart_store.ids)
    else:
        paths = [Path(args.window_cache) / ("%s.parquet" % s)
                 for s in ("train", "val", "test")]
        paths = [p for p in paths if p.is_file()]
        store = WindowVectorStore.load(paths, dim, cross_cfg["max_windows"])
        store_ids = set(store.row)
        print("[cross] window cache %s charts=%d from %s"
              % (args.window_cache, len(store), [p.name for p in paths]), flush=True)

    df = df[df.beatmap_id.isin(store_ids)].copy()
    train = df[df[args.split_col] == "train"].copy()
    val = df[df[args.split_col] == "val"].copy()
    test = df[df[args.split_col] == "test"].copy()
    for name, frame in (("train", train), ("val", val), ("test", test)):
        if "label_ok" in frame.columns:
            if name == "train":
                train = train[train.label_ok].copy()
            elif name == "val":
                val = val[val.label_ok].copy()
            else:
                test = test[test.label_ok].copy()

    if getattr(args, "limit_train_rows", 0):
        train = train.head(int(args.limit_train_rows)).copy()

    if args.level1 == "ft":
        cache = sce.ChartCache(chart_store, args.frame_hz, window_frames,
                               args.sigma_ms,
                               int(round(args.min_valid_sec * args.frame_hz)),
                               spec=attrspec)
        channels = {"n_channels": int(attrspec.n_channels),
                    "groups": list(attrspec.groups),
                    "names": list(attrspec.names)}
    else:
        meta = _read_cache_manifest(args.window_cache)
        channels = {"n_channels": meta.get("n_channels"),
                    "groups": [], "names": [],
                    "source": "window_cache_manifest"}

    if cross_cfg["ext_dim"]:
        all_ids = sorted(df.beatmap_id.unique().tolist())
        raw = load_ext_raw(all_ids, Path(args.ext_signals), Path(args.ext_meta))
        if ext_stats is None:
            train_ids = set(train.beatmap_id.unique().tolist())
            rows = np.array([i for i, c in enumerate(all_ids) if c in train_ids],
                            dtype=np.int64)
            if rows.size == 0:
                raise SystemExit("no train chart for the ext5 statistics")
            ext_stats = fit_ext_stats(raw, rows, cross_cfg["ext_indicator"])
            print("[cross] ext5 fit on %d train charts (coverage %.4f)"
                  % (rows.size, ext_stats["train_coverage"]), flush=True)
        z = apply_ext(raw, ext_stats)
        exts = {int(c): z[i] for i, c in enumerate(all_ids)}
        covered = int(np.isfinite(raw).all(axis=1).sum())
        print("[cross] ext5 charts=%d fully_covered=%d dim=%d"
              % (len(all_ids), covered, cross_cfg["ext_dim"]), flush=True)

    ctx = Context(mode=args.level1, dim=dim, window_frames=window_frames,
                  level2=str(getattr(args, "level2", "cross")),
                  max_windows=int(cross_cfg["max_windows"]),
                  windows_per_chart=int(args.windows_per_chart),
                  level1=level1, cache=cache, store=store, ext_map=exts,
                  ext_dim=int(cross_cfg["ext_dim"]), ext_stats=ext_stats,
                  channels=channels)
    return ctx, train, val, test


def _read_cache_manifest(cache_dir) -> dict:
    manifest = Path(cache_dir) / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text())
    return {}


# ---------------------------------------------------------------- evaluation
@torch.inference_mode()
def encode_charts(ctx: Context, cross, head, chart_ids, args, device,
                  batch_charts: int = 8) -> dict[int, float]:
    out = {}
    if not chart_ids:
        return out
    modules = [m for m in (cross, head, ctx.level1 if ctx.mode == "ft" else None)
               if m is not None]
    with sce.preserve_eval(*modules):
        for i in range(0, len(chart_ids), batch_charts):
            chunk = list(chart_ids[i:i + batch_charts])
            batch = sce.to_device(eval_batch(chunk, ctx), device)
            d, _, _ = encode_cross(ctx, cross, head, batch)
            vals = d.detach().float().cpu().numpy()
            if not np.isfinite(vals).all():
                print("[cross] non-finite eval d: %d/%d"
                      % (int((~np.isfinite(vals)).sum()), len(vals)), flush=True)
                vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            for c, v in zip(chunk, vals):
                out[int(c)] = float(v)
    return out


def window_coverage(ctx: Context, chart_ids) -> pd.DataFrame:
    rows = []
    if ctx.mode == "frozen":
        for c in chart_ids:
            rows.append(ctx.store.coverage_row(int(c)))
        return pd.DataFrame(rows)
    for c in chart_ids:
        _, n_frames = ctx.cache.get(int(c))
        starts_all = sce.window_starts(n_frames, ctx.window_frames)
        starts = starts_all[:ctx.max_windows] if ctx.max_windows > 0 else starts_all
        if not starts:
            starts = [0]
        used = sum(max(0, min(ctx.window_frames, n_frames - s)) for s in starts)
        rows.append({"beatmap_id": int(c), "n_frames": int(n_frames),
                     "n_windows_all": int(len(starts_all)),
                     "n_windows_used": int(len(starts)),
                     "frames_used": int(used), "frames_total": int(n_frames),
                     "coverage": float(used / n_frames) if n_frames else 0.0})
    return pd.DataFrame(rows)


def export_scores(ctx, cross, head, args, device, out_dir: Path, info: dict,
                  test_charts, val_charts) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    repeat = max(1, int(args.repeat_eval))
    d_test = d_val = None
    max_diff = 0.0
    nll_first = nll_last = float("nan")
    for _ in range(repeat):
        cur_test = encode_charts(ctx, cross, head, test_charts, args, device,
                                 batch_charts=args.eval_batch_charts)
        cur_val = (encode_charts(ctx, cross, head, val_charts, args, device,
                                 batch_charts=args.eval_batch_charts)
                   if val_charts else {})
        if d_test is not None:
            keys = sorted(set(d_test) & set(cur_test))
            if keys:
                max_diff = max(max_diff, max(abs(d_test[c] - cur_test[c]) for c in keys))
        d_test, d_val = cur_test, cur_val
    for name, dmap in (("d_test", d_test), ("d_val", d_val)):
        if dmap is not None:
            pd.DataFrame({"beatmap_id": list(dmap.keys()),
                          "d": list(dmap.values())}).to_parquet(
                out_dir / ("%s.parquet" % name), index=False)
    coverage = window_coverage(ctx, test_charts)
    coverage.to_parquet(out_dir / "window_coverage.parquet", index=False)
    nll_last = sce.val_nll(args._test_df, d_test, args.rank_weighting)
    out = {
        "task": args.task,
        "arch": "hierarchical_cross_window",
        "level1": args.level1,
        "level2": getattr(ctx, "level2", "cross"),
        "cross": ({k: info[k] for k in ("layers", "heads", "ff_mult", "dropout",
                                        "max_windows", "ext", "ext_dim", "residual")}
                  if getattr(ctx, "level2", "cross") == "cross" else None),
        "ext_stats": ctx.ext_stats,
        "split_table": str(args.split_table),
        "split_col": args.split_col,
        "max_windows": int(args.max_windows),
        "windows_per_chart": int(args.windows_per_chart),
        "n_test_charts": int(len(test_charts)),
        "n_val_charts": int(len(val_charts)),
        "n_windows_all": int(coverage.n_windows_all.sum()),
        "n_windows_used": int(coverage.n_windows_used.sum()),
        "coverage_mean": float(coverage.coverage.mean()),
        "repeat_eval": int(repeat),
        "repeat_max_abs_diff": float(max_diff),
        "nll_test": float(nll_last),
        "rank_weighting": args.rank_weighting,
        "git_rev": sce.git_rev(ROOT),
        "config": str(args.config),
        "config_sha256": sce.config_sha256(args.config),
    }
    out.update(info.get("extra", {}))
    (out_dir / "score_metrics.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    (out_dir / "score_config.json").write_text(
        json.dumps(clean_args(args), indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False), flush=True)
    if repeat > 1 and max_diff > args.eval_diff_tol:
        raise SystemExit("eval is not deterministic: max|d1-d2|=%.3g > %.3g"
                         % (max_diff, args.eval_diff_tol))
    return out


# ---------------------------------------------------------------------- train
def clean_args(args) -> dict:
    """JSON/pickle-safe copy of the CLI namespace.

    Underscore keys hold live objects (the test frame used for the in-export NLL),
    so they must never reach config.json or a checkpoint.
    """
    out = {}
    for k, v in vars(args).items():
        if k.startswith("_"):
            continue
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


def save_ckpt(out_dir: Path, manifest: dict, kind: str, payload: dict) -> dict:
    path = out_dir / ("%s.pt" % kind)
    sce.atomic_torch_save(payload, path)
    rec = {"path": str(path), "step": payload["step"],
           "pair_views": payload["pair_views"],
           "sha256": sce.sha256_file(path)}
    manifest[kind] = rec
    (out_dir / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return rec


def train_main(args) -> int:
    t0 = time.time()
    if not args.split_table:
        raise SystemExit("--split-table is required for training")
    if args.rank_weighting != "pair":
        raise SystemExit("the cross-window arms implement --rank-weighting pair only")
    sce.set_deterministic(args.seed)
    rng = np.random.default_rng(args.seed)
    device = sce.resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(clean_args(args), indent=1, ensure_ascii=False) + "\n")

    if args.level1 == "ft":
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        ck_cfg = sce.resolve_cfg(args, ck)
    else:
        ck_cfg = sce.load_config(args.config)
    # The level-1 architecture comes from the checkpoint, but the level-2
    # geometry and the no-ext / ext choice are properties of *this run*, so they
    # come from --config (see the two b / b_ext configs) and the CLI.
    cross_cfg = resolve_cross_cfg(sce.load_config(args.config), args)
    cross_cfg["dim"] = int(ck_cfg["model"]["dim"])
    if int(args.max_windows) not in (0, cross_cfg["max_windows"]):
        raise SystemExit("--max-windows %d != cross_window.max_windows %d"
                         % (args.max_windows, cross_cfg["max_windows"]))

    ctx, train, val, test = build_context(args, cross_cfg, device)
    print("[cross] train rows=%d charts=%d | val rows=%d charts=%d | test charts=%d"
          % (len(train), train.beatmap_id.nunique(), len(val),
             val.beatmap_id.nunique(), test.beatmap_id.nunique()), flush=True)
    cross, head = build_modules(ctx, cross_cfg, args.hid, args.dropout, device)
    n_cross = sum(p.numel() for p in cross.parameters()) if cross is not None else 0
    print("[cross] level2=%s params=%s (dim=%d layers=%d heads=%d ext_dim=%d)"
          % (ctx.level2, format(n_cross, ","), ctx.dim, cross_cfg["layers"],
             cross_cfg["heads"], cross_cfg["ext_dim"]), flush=True)
    init_info = {}
    if getattr(args, "init_cross", None) and cross is not None:
        init_info = init_level2_from(cross, head, args.init_cross, device)

    players: dict[int, list[dict]] = {}
    for _, r in train.iterrows():
        players.setdefault(int(r["player_id"]), []).append(
            {"player": int(r["player_id"]), "chart": int(r["beatmap_id"]),
             "loss": float(r["loss"])})
    if not any(len(v) >= 2 for v in players.values()):
        raise SystemExit("no player has >=2 train charts")

    opt = make_optimizer(ctx, cross, head, args)
    start_step = pair_views = row_views = 0
    best_val, best_step = float("inf"), -1
    if args.resume:
        ck_r = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ctx.mode == "ft":
            ctx.level1.load_state_dict(ck_r["model"])
        if cross is not None:
            load_module_state(cross, ck_r.get("cross"), "cross")
        load_module_state(head, ck_r.get("head"), "head")
        opt.load_state_dict(ck_r["opt"])
        start_step = int(ck_r.get("step", 0))
        pair_views = int(ck_r.get("pair_views", 0))
        row_views = int(ck_r.get("row_views", 0))
        best_val = float(ck_r.get("best_val", float("inf")))
        best_step = int(ck_r.get("best_step", -1))
        print("[cross] resumed step=%d pair_views=%d" % (start_step, pair_views),
              flush=True)

    if ctx.mode == "ft" and args.freeze == "all":
        ctx.level1.eval()
    elif ctx.mode == "ft":
        ctx.level1.train()
    if cross is not None:
        cross.train()
    head.train()

    manifest = (json.loads((out_dir / "checkpoint_manifest.json").read_text())
                if (out_dir / "checkpoint_manifest.json").exists() else {})

    def payload(kind: str) -> dict:
        return {
            "format_version": 2,
            "kind": kind,
            "arch": "hierarchical_cross_window",
            "level1": ctx.mode,
            "cfg": copy.deepcopy(ck_cfg),
            "cross_cfg": dict(cross_cfg),
            "channels": ctx.channels,
            "model": sce.snapshot_state(ctx.level1) if ctx.mode == "ft" else None,
            "level2": ctx.level2,
            "cross": sce.snapshot_state(cross) if cross is not None else None,
            "head": sce.snapshot_state(head),
            "ext_stats": ctx.ext_stats,
            "opt": opt.state_dict() if (kind == "last" and not args.no_save_optimizer) else None,
            "step": step, "pair_views": pair_views, "row_views": row_views,
            "best_val": best_val, "best_step": best_step,
            "args": clean_args(args), "git_rev": sce.git_rev(ROOT),
            "config_sha256": sce.config_sha256(args.config),
            "level1_ckpt": str(args.ckpt) if args.ckpt else None,
            "level1_ckpt_sha256": (sce.sha256_file(Path(args.ckpt))
                                   if args.ckpt and Path(args.ckpt).is_file() else None),
            "window_cache": str(args.window_cache) if args.window_cache else None,
            "init_cross": init_info or None,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    log_f = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    bad_batches = 0
    step = start_step
    t_start = time.time()
    amp = args.bf16 and device.type == "cuda"
    snapshot_at = None
    while True:
        if pair_views >= args.pair_views and (args.row_views <= 0 or row_views >= args.row_views):
            break
        if args.max_steps and step >= args.max_steps:
            break
        rows = sce.sample_rows(players, args, rng)
        batch = sce.to_device(build_batch(rows, ctx, rng), device)
        with torch.autocast("cuda", dtype=torch.bfloat16) if amp else torch.autocast("cpu", enabled=False):
            d, z, c = encode_cross(ctx, cross, head, batch)
            loss = sce.bt_loss(d, batch["pair_i"], batch["pair_j"], batch["pair_y"],
                               None)
        if not torch.isfinite(loss):
            bad_batches += 1
            if bad_batches % 50 == 1:
                print("[cross] skip non-finite loss step=%d bad=%d charts=%s"
                      % (step, bad_batches, batch["chart_ids"][:6]), flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for p in head.parameters()]
        if cross is not None:
            params += [p for p in cross.parameters()]
        if ctx.mode == "ft":
            params += [p for p in ctx.level1.parameters() if p.requires_grad]
        gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        if not torch.isfinite(gn):
            bad_batches += 1
            if bad_batches % 50 == 1:
                print("[cross] skip non-finite grad step=%d bad=%d"
                      % (step, bad_batches), flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        step += 1
        pair_views += int(batch["pair_i"].numel())
        row_views += int(batch["n_rows"])
        if (args.snapshot_pair_views and snapshot_at is None
                and pair_views >= args.snapshot_pair_views):
            rec = save_ckpt(out_dir, manifest, "views_%d" % int(args.snapshot_pair_views),
                            payload("snapshot"))
            snapshot_at = int(pair_views)
            print("[cross] snapshot %s step=%d pair_views=%d"
                  % (rec["path"], step, pair_views), flush=True)
        if step % args.log_every == 0:
            rec = {"step": step, "pair_views": pair_views, "row_views": row_views,
                   "loss": float(loss.detach().cpu()), "grad_norm": float(gn),
                   "sec": round(time.time() - t_start, 1)}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print("[cross] step=%d pairs=%d loss=%.4f gn=%.2f %s"
                  % (step, pair_views, rec["loss"], gn,
                     sce.human_time(time.time() - t_start)), flush=True)
        if args.benchmark_views and step >= args.benchmark_views:
            break
        if args.eval_every and step % args.eval_every == 0:
            val_charts = sorted(val.beatmap_id.unique().tolist())
            dval = encode_charts(ctx, cross, head, val_charts, args, device)
            vnll = sce.val_nll(val, dval, args.rank_weighting)
            print("[cross] step=%d val_nll=%.5f pairs=%d" % (step, vnll, pair_views),
                  flush=True)
            log_f.write(json.dumps({"step": step, "val_nll": vnll}) + "\n")
            log_f.flush()
            if np.isfinite(vnll) and vnll < best_val - 1e-6:
                best_val, best_step = vnll, step
                save_ckpt(out_dir, manifest, "best", payload("best"))
        if args.save_every and step % args.save_every == 0:
            save_ckpt(out_dir, manifest, "last", payload("last"))
    rec = save_ckpt(out_dir, manifest, "last", payload("last"))
    log_f.close()

    export_path = out_dir / ("%s.pt" % args.export_checkpoint)
    if not export_path.exists():
        print("[cross] %s missing; falling back to last.pt" % export_path, flush=True)
        export_path = out_dir / "last.pt"
    ck_x = torch.load(export_path, map_location="cpu", weights_only=False)
    if ctx.mode == "ft":
        ctx.level1.load_state_dict(ck_x["model"])
    if cross is not None:
        load_module_state(cross, ck_x.get("cross"), "cross")
    load_module_state(head, ck_x.get("head"), "head")

    args._test_df = test
    info = dict(cross_cfg)
    info["extra"] = {
        "steps": step, "pair_views": pair_views, "row_views": row_views,
        "best_val_nll": best_val, "best_step": best_step,
        "checkpoint_export": str(export_path),
        "checkpoint_export_sha256": sce.sha256_file(export_path),
        "checkpoint_kind": ck_x.get("kind"),
        "checkpoint_step": ck_x.get("step"),
        "level2_params": int(n_cross),
        "bad_batches": int(bad_batches),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_train_charts": int(train.beatmap_id.nunique()),
    }
    out = export_scores(ctx, cross, head, args, device, out_dir, info,
                        sorted(test.beatmap_id.unique().tolist()),
                        sorted(val.beatmap_id.unique().tolist()))
    metrics = {
        "task": args.task,
        "arch": "hierarchical_cross_window",
        "level1": ctx.mode,
        "freeze": args.freeze if ctx.mode == "ft" else "frozen",
        "unfreeze_blocks": args.unfreeze_blocks if ctx.mode == "ft" else 0,
        "cross": {k: cross_cfg[k] for k in ("layers", "heads", "ff_mult", "dropout",
                                           "max_windows", "ext", "ext_dim",
                                           "residual")},
        "ext_stats": ctx.ext_stats,
        "channels": ctx.channels,
        "rank_weighting": args.rank_weighting,
        "windows_per_chart": int(args.windows_per_chart),
        "eval_max_windows": int(args.max_windows),
        "hid": int(args.hid),
        "dropout": float(args.dropout),
        "lr_encoder": float(args.lr_encoder),
        "lr_head": float(args.lr_head),
        "seed": int(args.seed),
        "bf16": bool(args.bf16),
        "init_level2": init_info or None,
        "git_rev": sce.git_rev(ROOT),
    }
    metrics.update(info["extra"])
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=1, ensure_ascii=False) + "\n")
    print("[cross] done in %s (nll=%.6f)" % (sce.human_time(time.time() - t0),
                                             out["nll_test"]), flush=True)
    return 0


# ----------------------------------------------------------------- score-only
def score_main(args) -> int:
    if args.task != "rank":
        raise SystemExit("score-only supports --task rank only")
    sce.set_deterministic(args.seed)
    device = sce.resolve_device(args.device)
    ck_path = Path(args.checkpoint) if args.checkpoint else None
    if ck_path is None and args.run_dir and args.checkpoint_kind:
        ck_path = Path(args.run_dir) / ("%s.pt" % args.checkpoint_kind)
    if ck_path is None or not ck_path.is_file():
        raise SystemExit("score-only needs --checkpoint (or --run-dir + --checkpoint-kind)")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    if ck.get("arch") != "hierarchical_cross_window":
        raise SystemExit("%s is not a hierarchical checkpoint" % ck_path)
    cross_cfg = dict(ck["cross_cfg"])
    ck_args = ck.get("args") or {}
    for key in ("config", "hid", "dropout", "window_sec", "frame_hz", "sigma_ms",
                "min_valid_sec", "windows_per_chart", "max_windows"):
        if key in ck_args:
            setattr(args, key, ck_args[key])
    args.level1 = ck["level1"]
    args.level2 = ck.get("level2", "cross")
    args.ext_stats = ck.get("ext_stats")
    args.init_cross = None  # level 2 comes from this checkpoint, not from B0
    if args.split_table is None:
        args.split_table = ck_args.get("split_table")
    if ctx_ckpt := ck.get("level1_ckpt"):
        args.ckpt = str(ctx_ckpt)
    if args.level1 == "frozen" and not args.window_cache:
        args.window_cache = ck.get("window_cache")
    ctx, train, val, test = build_context(args, cross_cfg, device)
    cross, head = build_modules(ctx, cross_cfg, args.hid, args.dropout, device)
    if ctx.mode == "ft":
        ctx.level1.load_state_dict(ck["model"])
    if cross is not None:
        load_module_state(cross, ck.get("cross"), "cross")
    load_module_state(head, ck.get("head"), "head")
    if cross is not None:
        cross.eval()
    head.eval()
    info = dict(cross_cfg)
    info["extra"] = {"checkpoint": str(ck_path),
                     "checkpoint_kind": ck.get("kind"),
                     "checkpoint_step": ck.get("step"),
                     "checkpoint_sha256": sce.sha256_file(ck_path),
                     "pair_views": ck.get("pair_views")}
    out_dir = Path(args.out_dir)
    args._test_df = test
    export_scores(ctx, cross, head, args, device, out_dir, info,
                  sorted(test.beatmap_id.unique().tolist()),
                  sorted(val.beatmap_id.unique().tolist()) if not val.empty else [])
    return 0


# ---------------------------------------------------------------- entry point
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["rank"], default="rank")
    ap.add_argument("--level1", choices=["ft", "frozen"], default="ft")
    ap.add_argument("--level2", choices=["cross", "mean"], default="cross",
                    help="cross = level-2 Transformer; mean = the C/D mean-pool "
                         "control (frozen-level-1 pilot only)")
    ap.add_argument("--ckpt", default=None, help="a20d level-1 checkpoint (--level1 ft)")
    ap.add_argument("--window-cache", default=None,
                    help="Stage-0 cache dir (--level1 frozen)")
    ap.add_argument("--config", default="data2vec_main/configs/audio_style_a20_b.yaml")
    ap.add_argument("--freeze", choices=["all", "topk", "none"], default="topk")
    ap.add_argument("--unfreeze-blocks", type=int, default=4)
    ap.add_argument("--split-table", default=None)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--window-sec", type=float, default=16.0)
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--sigma-ms", type=float, default=8.0)
    ap.add_argument("--min-valid-sec", type=float, default=1.0)
    ap.add_argument("--windows-per-chart", type=int, default=4)
    ap.add_argument("--max-windows", type=int, default=24)
    ap.add_argument("--players-per-batch", type=int, default=4)
    ap.add_argument("--charts-per-player", type=int, default=6)
    ap.add_argument("--rank-weighting", choices=["pair", "record"], default="pair")
    ap.add_argument("--pair-views", type=int, default=1_000_000)
    ap.add_argument("--row-views", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--lr-encoder", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--wd-encoder", type=float, default=0.01)
    ap.add_argument("--wd-head", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--benchmark-views", type=int, default=0)
    ap.add_argument("--snapshot-pair-views", type=int, default=0)
    ap.add_argument("--no-save-optimizer", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--checkpoint-kind", choices=["best", "last"], default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--repeat-eval", type=int, default=2)
    ap.add_argument("--eval-diff-tol", type=float, default=1e-6)
    ap.add_argument("--eval-batch-charts", type=int, default=8)
    ap.add_argument("--export-checkpoint", choices=["last", "best"], default="last")
    ap.add_argument("--cross-layers", type=int, default=0)
    ap.add_argument("--cross-heads", type=int, default=0)
    ap.add_argument("--cross-ff-mult", type=int, default=0)
    ap.add_argument("--cross-dropout", type=float, default=None)
    ap.add_argument("--cross-residual", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="mean-anchored level 2 (overrides cross_window.residual)")
    ap.add_argument("--ext", choices=["auto", "none", "token"], default="auto")
    ap.add_argument("--ext-indicator", action=argparse.BooleanOptionalAction,
                    default=None)
    ap.add_argument("--init-cross", default=None,
                    help="level-2 + head state to start from (Stage-1 B0 checkpoint)")
    ap.add_argument("--ext-signals",
                    default="data/processed/rank_signals_1k.parquet")
    ap.add_argument("--ext-meta", default="data/processed/beatmap_meta_full.csv")
    ap.add_argument("--limit-train-rows", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.score_only:
        return score_main(args)
    return train_main(args)


if __name__ == "__main__":
    raise SystemExit(main())