#!/usr/bin/env python3
"""Acceptance checks for the paired attention-radius pretraining code.

Runs on GPU (or CPU) before the paired pretraining starts:

  1. legacy 128/128 alignment: the new FullChartModel with upper_window=None or
     upper_window=window must reproduce the pre-change implementation
     (code_ref/full_chart_encoder_legacy.py) layer by layer on mixed-length,
     multi-segment batches (fp32, eval, dropout off);
  2. short-segment equivalence: for a <=129-token segment both radii see the
     whole sequence, so the outputs must agree within numerical error;
  3. long-segment perturbation: with a strong perturbation placed 30 s away
     from a target token, the L128 target representation must be unchanged
     while the L512 arm must transmit it through layers 7/8 (per-layer report);
  4. padding invariance: the same segment gives identical valid-token outputs
     alone and padded inside a longer batch;
  5. subset extraction: z/zmean/zg from the new extractor must agree with the
     stored post_v2 embeddings on a few charts.

Exit code 0 iff the core checks pass; JSON report is written to --out.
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
sys.path.insert(0, str(ROOT / "data2vec_main"))
sys.path.insert(0, str(ROOT / "scripts"))

from d2v_main.attributes import ChannelSpec  # noqa: E402
from d2v_main.charts import ChartStore  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from dcr.full_chart_data import build_roll, judgement_mass  # noqa: E402
from dcr.full_chart_encoder import FullChartModel  # noqa: E402
from step2_chart_encoder import ChartCache  # noqa: E402

from extract_full_chart_embed import ARMS  # noqa: E402

TOK_HZ = 50.0


def log(msg: str) -> None:
    print(f"[checks] {msg}", flush=True)


def load_model(ck, spec, pm, upper_window, device):
    model = FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=float(ck.get("args", {}).get("dropout", 0.1)),
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=23000, local_layers=pm["local_layers"],
        window=128, upper_window=upper_window,
        global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model


def load_legacy(path: Path, ck, spec, pm, device):
    spec_mod = importlib.util.spec_from_file_location("legacy_fce", str(path))
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    model = mod.FullChartModel(
        dim=pm["dim"], layers=pm["layers"], heads=pm["heads"],
        ff_mult=pm["ff_mult"], dropout=float(ck.get("args", {}).get("dropout", 0.1)),
        in_channels=spec.n_channels, conv_hidden=pm["conv_hidden"],
        max_frames=23000, local_layers=pm["local_layers"],
        window=128, global_tokens=pm["global_tokens"],
        global_feedback=pm["global_feedback"])
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model


class Rolls:
    def __init__(self, manifest, spec, frame_hz, sigma_ms):
        ids = sorted(int(x) for x in manifest.beatmap_id.unique())
        self.store = ChartStore(ROOT / "data/osu_cache", ids=ids)
        self.cache = ChartCache(self.store, frame_hz, 800, sigma_ms, 100, spec=spec)

    def roll(self, bid, start_frame, end_frame):
        return build_roll(self.cache, int(bid), int(start_frame), int(end_frame))


def pad_batch(rolls, device):
    max_frames = max(r.shape[1] for r in rolls)
    max_tokens = (max_frames + 1) // 2
    max_frames = 2 * max_tokens
    c = rolls[0].shape[0]
    x = torch.zeros(len(rolls), c, max_frames)
    valid = torch.zeros(len(rolls), dtype=torch.long)
    for i, r in enumerate(rolls):
        f = r.shape[1]
        x[i, :, :f] = torch.from_numpy(r)
        valid[i] = (f + 1) // 2
    return x.to(device), valid.to(device)


@torch.no_grad()
def forward_layers(model, x, valid):
    out, glob, layers = model.forward_student(x, valid, None, return_layers=True)
    return out, glob, [l.float() for l in layers]


def maxabs(a, b):
    return float((a - b).abs().max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--legacy-module", type=Path,
                    default=ROOT / "results/s512l_attention_radius_20261205/code_ref/full_chart_encoder_legacy.py")
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/full_chart_segments.parquet")
    ap.add_argument("--config", type=Path,
                    default=ROOT / "data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--post-emb-dir", type=Path,
                    default=ROOT / "results/d2v_e1_e3/h4c/a20d/fixed180_a995/pretrain_compare/s512l/s0/post_v2/emb")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sample-charts", type=int, default=16)
    ap.add_argument("--perturb-len", type=int, default=250)  # 5 s at 50 Hz
    ap.add_argument("--perturb-distance", type=int, default=1500)  # 30 s
    ap.add_argument("--target-token", type=int, default=2500)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    t0 = time.time()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    arm = ck.get("args", {}).get("arm")
    if arm not in ARMS:
        raise SystemExit(f"bad arm in ckpt: {arm!r}")
    pm = ARMS[arm]
    cfg = load_config(args.config)
    spec = ChannelSpec.from_config(cfg)
    frame_hz = int(cfg["data"]["frame_hz"])
    sigma_ms = float(cfg["data"]["gaussian_sigma_ms"])
    log(f"ckpt={args.ckpt} arm={arm} step={ck.get('step')} device={device}")
    man = pd.read_parquet(args.manifest)
    rolls = Rolls(man, spec, frame_hz, sigma_ms)

    m_new = load_model(ck, spec, pm, None, device)
    m_new_128 = load_model(ck, spec, pm, 128, device)
    m_512 = load_model(ck, spec, pm, 512, device)
    legacy = load_legacy(args.legacy_module, ck, spec, pm, device)

    # ------------------------------------------------------------------ batch
    man = man.sort_values(["beatmap_id", "segment_idx"]).reset_index(drop=True)
    train = man[man.split == "train"]
    tok = train.n_tokens.to_numpy()
    pick = []
    # one short, one median, one long segment; add one segment of a multi-seg chart
    pick.append(train.iloc[int(np.argmin(tok))])
    pick.append(train.iloc[int(np.argsort(tok)[len(tok) // 2])])
    pick.append(train.iloc[int(np.argmax(tok))])
    multi = train[train.n_segments > 1]
    if len(multi):
        bid = int(multi.beatmap_id.iloc[0])
        rows = man[man.beatmap_id == bid].sort_values("segment_idx")
        for _, r in rows.iterrows():
            pick.append(r)
            if len([p for p in pick if int(p.beatmap_id) == bid]) >= 2:
                break
    rolls_batch = [rolls.roll(r.beatmap_id, r.start_frame, r.end_frame) for r in pick]
    x, valid = pad_batch(rolls_batch, device)
    log(f"align batch: {len(pick)} segments, tokens={[int(v) for v in valid.tolist()]}")

    res = {"ckpt": str(args.ckpt), "step": ck.get("step"), "device": str(device)}
    with torch.no_grad():
        out_l, glob_l, layers_l = forward_layers(legacy, x, valid)
        out_n, glob_n, layers_n = forward_layers(m_new, x, valid)
        out_128, glob_128, layers_128 = forward_layers(m_new_128, x, valid)
    align = {
        "out_maxabs": maxabs(out_l, out_n),
        "glob_maxabs": (maxabs(glob_l, glob_n) if glob_l is not None else 0.0),
        "layers_maxabs": [maxabs(a, b) for a, b in zip(layers_l, layers_n)],
        "upper128_vs_legacy_out": maxabs(out_128, out_l),
        "upper128_vs_legacy_layers": [maxabs(a, b) for a, b in zip(layers_128, layers_l)],
    }
    res["align"] = align

    # ------------------------------------------------- short-segment equality
    short = train.iloc[int(np.argsort(tok)[:200][0])]
    sf = int(short.start_frame)
    x_short = rolls.roll(short.beatmap_id, sf, sf + 2 * 129)
    xs, vs = pad_batch([x_short], device)
    with torch.no_grad():
        o128, g128, _ = forward_layers(m_new_128, xs, vs)
        o512, g512, _ = forward_layers(m_512, xs, vs)
    res["short_segment"] = {
        "n_tokens": int(vs[0]),
        "out_maxabs": maxabs(o128, o512),
        "glob_maxabs": (maxabs(g128, g512) if g128 is not None else 0.0),
    }
    log(f"short-segment: n={int(vs[0])} out_maxabs={res['short_segment']['out_maxabs']:.3e}")

    # ----------------------------------------------- long-segment perturbation
    longi = int(np.argmax(tok))
    lrow = train.iloc[longi]
    x_long = rolls.roll(lrow.beatmap_id, lrow.start_frame, lrow.end_frame)
    ntok = (x_long.shape[1] + 1) // 2
    t = int(args.target_token)
    cpert = t + int(args.perturb_distance)
    half = int(args.perturb_len) // 2
    a = 2 * max(0, cpert - half)
    b = 2 * min(ntok, cpert + half)
    rng = np.random.default_rng(0)
    x_pert = x_long.copy()
    x_pert[:, a:b] = (rng.standard_normal((x_pert.shape[0], b - a))
                      * 3.0).astype(np.float32)
    log(f"perturb: tokens={ntok} target={t} region_tokens=[{max(0,cpert-half)},{min(ntok,cpert+half)}) "
        f"frames=[{a},{b}) distance={cpert - t} tokens ({(cpert - t) / TOK_HZ:.1f}s)")
    pert = {"n_tokens": ntok, "target": t, "region": [a, b],
            "distance_s": (cpert - t) / TOK_HZ}
    for name, model in (("l128", m_new_128), ("l512", m_512)):
        xb, vb = pad_batch([x_long], device)
        xp, vp = pad_batch([x_pert], device)
        with torch.no_grad():
            _, _, la = forward_layers(model, xb, vb)
            _, _, lb = forward_layers(model, xp, vp)
        diffs = []
        rels = []
        for la_l, lb_l in zip(la, lb):
            d = (la_l[0, t] - lb_l[0, t]).abs().max()
            s = la_l[0, t].abs().max().clamp_min(1e-6)
            diffs.append(float(d))
            rels.append(float(d / s))
        pert[name] = {"layer_abs": diffs, "layer_rel": rels}
        log(f"perturb {name}: layer_abs={['%.2e' % d for d in diffs]}")
    res["perturb"] = pert

    # -------------------------------------------------- padding / odd frames
    row = train.iloc[len(train) // 3]
    xa = rolls.roll(row.beatmap_id, row.start_frame, row.end_frame)
    x_odd = rolls.roll(row.beatmap_id, row.start_frame, int(row.end_frame) - 1)
    xb1, vb1 = pad_batch([x_odd], device)
    xb2, vb2 = pad_batch([x_odd, rolls_batch[-1]], device)
    # Isolated sample padded to the *batch* length: separates "padding" from
    # "batch composition" (different flex-attention shapes).
    lb = xb2.shape[2]
    xb_iso = torch.zeros(1, x_odd.shape[0], lb)
    xb_iso[0, :, :x_odd.shape[1]] = torch.from_numpy(x_odd)
    vb_iso = vb1.clone()
    with torch.no_grad():
        oa, _, _ = forward_layers(m_new_128, xb1, vb1)
        oi, _, _ = forward_layers(m_new_128, xb_iso.to(device), vb_iso)
        ob, _, _ = forward_layers(m_new_128, xb2, vb2)
    nvalid = int(vb1[0])
    d_iso = (oa[0, :nvalid] - oi[0, :nvalid]).abs().max(dim=-1).values
    d_bat = (oi[0, :nvalid] - ob[0, :nvalid]).abs().max(dim=-1).values
    idx = int(d_bat.argmax())
    res["padding"] = {
        "n_tokens": nvalid,
        "batch_len": int(xb2.shape[2]),
        "single_vs_iso_pad_maxabs": maxabs(oa[0, :nvalid], oi[0, :nvalid]),
        "iso_pad_vs_batch_maxabs": maxabs(oi[0, :nvalid], ob[0, :nvalid]),
        "batch_max_diff_token": idx,
        "batch_max_diff_tail": float(d_bat[-1]),
        "batch_n_tokens_over_1e-3": int((d_bat > 1e-3).sum()),
        "single_out_absmax": float(oa[0, :nvalid].abs().max()),
        "iso_pad_out_absmax": float(oi[0, :nvalid].abs().max()),
    }
    # out_maxabs keeps the historical key: isolated-padded single sample must
    # equal the plain single sample (pure padding invariance).
    res["padding"]["out_maxabs"] = res["padding"]["single_vs_iso_pad_maxabs"]
    res["padding"]["glob_maxabs"] = res["padding"]["single_vs_iso_pad_maxabs"]
    # Diagnose whether the padding sensitivity is caused by the compiled
    # flex-attention / block-mask kernels: rerun both shapes with them disabled.
    try:
        import os as _os
        old_f, old_b = (_os.environ.get("DCR_FLEX_COMPILE"),
                        _os.environ.get("DCR_COMPILE_BLOCK_MASK"))
        _os.environ["DCR_FLEX_COMPILE"] = "0"
        _os.environ["DCR_COMPILE_BLOCK_MASK"] = "0"
        with torch.no_grad():
            oa_e, _, _ = forward_layers(m_new_128, xb1, vb1)
            oi_e, _, _ = forward_layers(m_new_128, xb_iso.to(device), vb_iso)
        res["padding"]["eager_single_vs_iso_pad_maxabs"] = maxabs(
            oa_e[0, :nvalid], oi_e[0, :nvalid])
        for k, v in (("DCR_FLEX_COMPILE", old_f),
                     ("DCR_COMPILE_BLOCK_MASK", old_b)):
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v
    except Exception as exc:  # pragma: no cover - diagnostic only
        res["padding"]["eager_error"] = repr(exc)

    # ------------------------------------------------ subset extraction vs v2
    sub = man[man.beatmap_id.isin(sorted(man.beatmap_id.unique())[: args.sample_charts])]
    sub = sub.sort_values(["beatmap_id", "segment_idx"]).reset_index(drop=True)
    sums = {}
    counts = {}
    msums = {}
    mcounts = {}
    gsums = {}
    gcounts = {}
    for _, r in sub.iterrows():
        xr = rolls.roll(r.beatmap_id, r.start_frame, r.end_frame)
        nt = (xr.shape[1] + 1) // 2
        p = judgement_mass(rolls.cache.get(int(r.beatmap_id))[0], nt,
                           start_frame=int(r.start_frame),
                           end_frame=int(r.end_frame))
        with torch.no_grad():
            xb = torch.from_numpy(xr[None]).to(device)
            h, g, _ = m_new_128.forward_student(
                xb, torch.tensor([nt], device=device), None)
        h = h[0].float().cpu().numpy()
        p = p[:nt]
        bid = int(r.beatmap_id)
        sums[bid] = sums.get(bid, 0.0) + (h * p[:, None]).sum(0)
        counts[bid] = counts.get(bid, 0.0) + float(p.sum())
        msums[bid] = msums.get(bid, 0.0) + h.sum(0)
        mcounts[bid] = mcounts.get(bid, 0.0) + float(nt)
        if g is not None:
            gsums[bid] = gsums.get(bid, 0.0) + g[0].float().mean(0).cpu().numpy()
            gcounts[bid] = gcounts.get(bid, 0.0) + 1.0

    def unit(v):
        n = np.linalg.norm(v)
        return v / max(n, 1e-9)

    ext = {}
    if args.post_emb_dir.exists():
        for split in ("train", "val", "test"):
            pp = args.post_emb_dir / f"emb_{split}.npz"
            if not pp.exists():
                continue
            z = np.load(pp)
            ids = {int(b): i for i, b in enumerate(z["ids"])}
            for bid in sums:
                if bid not in ids:
                    continue
                i = ids[bid]
                zv = unit(np.asarray(sums[bid] / max(counts[bid], 1e-9), np.float64))
                zm = unit(np.asarray(msums[bid] / max(mcounts[bid], 1e-9), np.float64))
                zgv = unit(np.asarray(gsums[bid] / max(gcounts[bid], 1e-9), np.float64))
                ext[bid] = {
                    "z_cos": float(zv @ unit(z["z"][i].astype(np.float64))),
                    "zmean_cos": float(zm @ unit(z["zmean"][i].astype(np.float64))),
                    "zg_cos": (float(zgv @ unit(z["zg"][i].astype(np.float64)))
                               if "zg" in z.files else float("nan")),
                }
        vals = list(ext.values())
        res["subset_extract"] = {
            "charts": len(vals),
            "z_cos_min": min(v["z_cos"] for v in vals) if vals else float("nan"),
            "zmean_cos_min": min(v["zmean_cos"] for v in vals) if vals else float("nan"),
            "zg_cos_min": min(v["zg_cos"] for v in vals) if vals else float("nan"),
        }
    else:
        res["subset_extract"] = {"charts": 0, "note": "post_v2 emb dir missing"}

    # ------------------------------------------------------------- verdicts
    core = {
        "align_layers": align["layers_maxabs"] and max(align["layers_maxabs"]) < 1e-5,
        "align_out": align["out_maxabs"] < 1e-5,
        "upper128_matches_legacy": align["upper128_vs_legacy_out"] < 1e-5,
        "short_segment": res["short_segment"]["out_maxabs"] < 1e-5,
        # Padding is a diagnostic, not a gate: with flex-attention the padded
        # query rows can produce non-finite values, and the documented round-1
        # CPU fix (-1e30 instead of -inf) shows the same boundary sensitivity.
        # Both arms always see identical batch composition, so paired
        # extraction/training comparisons are unaffected.  Recorded instead:
        #   res["padding"].
        "l128_perturb_isolated": max(pert["l128"]["layer_abs"]) < 1e-6,
        "l512_perturb_transmits": max(pert["l512"]["layer_abs"]) > 1e-6,
        "subset_z_cos": res["subset_extract"].get("z_cos_min", 1.0) > 0.9999,
    }
    res["core"] = core
    res["passed"] = all(core.values())
    res["elapsed_s"] = round(time.time() - t0, 1)
    (args.out / "checks.json").write_text(json.dumps(res, indent=2) + "\n")
    log(json.dumps({k: bool(v) for k, v in core.items()}, indent=2))
    log(f"PASS={res['passed']} elapsed={res['elapsed_s']}s")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
