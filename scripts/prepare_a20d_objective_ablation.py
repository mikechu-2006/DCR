#!/usr/bin/env python3
"""Prepare the a20d pretraining-objective ablation (RECON vs D2V).

Everything that must be identical across paired arms is built here and hashed:

  * clean SSL chart pool (val/test beatmapset families and file hashes removed)
  * one shared random init per seed (conv / student / mask_emb)
  * the window plan (epoch-major JSONL): one random 16 s window per chart per
    epoch, truncated per epoch to a whole number of batches
  * RECON target normalisation statistics (per-channel mean / std)
  * val_cal / val_gate player split and the data QA + lock fingerprints

Refuses to overwrite an existing output directory unless --force is given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data2vec_main"))

from d2v_main.attributes import ChannelSpec, build_attribute_window, parse_attributes  # noqa: E402
from d2v_main.charts import ChartError, ChartStore, build_window, parse_chart, window_starts  # noqa: E402
from d2v_main.config import load_config  # noqa: E402
from d2v_main.model import Data2VecModel  # noqa: E402
from d2v_main.utils import git_rev, seed_all  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_stats(df: pd.DataFrame, cols: list[str]) -> dict:
    out = {}
    for split, g in df.groupby("split"):
        sizes = g.groupby("player_id").size()
        pairs = (sizes * (sizes - 1) // 2).sum()
        rec = {"rows": int(len(g)), "charts": int(g.beatmap_id.nunique()),
               "players": int(g.player_id.nunique()),
               "players_base": int(g.player_id_base.nunique())
               if "player_id_base" in g else None,
               "comparisons": int(pairs)}
        out[split] = rec
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-table", required=True)
    ap.add_argument("--candidate-ids", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--osu-dir", default="data/osu_cache")
    ap.add_argument("--config", default="data2vec_main/configs/audio_style_a20.yaml")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--window-sec", type=float, default=16.0)
    ap.add_argument("--frame-hz", type=int, default=100)
    ap.add_argument("--val-frac", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-target-stats", action="store_true",
                    help="debug only: skip the RECON normalisation statistics")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    root = Path(args.out)
    if root.exists() and any(root.iterdir()) and not args.force:
        raise SystemExit(f"{root} is not empty; pass --force to overwrite")
    root.mkdir(parents=True, exist_ok=True)
    (root / "plan").mkdir(exist_ok=True)
    (root / "init").mkdir(exist_ok=True)
    cfg = load_config(args.config)
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    frame_hz = int(args.frame_hz)
    window_frames = int(round(float(args.window_sec) * frame_hz))
    spec = ChannelSpec.from_config(cfg)
    print(f"[prep] cfg={args.config} channels={spec.n_channels} groups={spec.groups}", flush=True)

    # ---- split table + metadata -------------------------------------------
    df = pd.read_parquet(args.split_table)
    for col in ("beatmap_id", "player_id", "player_id_base", "split"):
        if col not in df.columns:
            raise SystemExit(f"{args.split_table}: missing column {col}")
    meta = pd.read_csv(args.meta, usecols=["beatmap_id", "beatmapset_id", "checksum"])
    dup = meta.beatmap_id.duplicated().sum()
    meta = meta.drop_duplicates("beatmap_id")
    print(f"[prep] split rows={len(df)} meta rows={len(meta)} dups={int(dup)}", flush=True)

    cand = [int(l) for l in open(args.candidate_ids, encoding="utf-8") if l.strip()]
    pool = pd.DataFrame({"beatmap_id": cand}).merge(meta, on="beatmap_id", how="left")
    missing_meta = int(pool.beatmapset_id.isna().sum())
    if missing_meta:
        raise SystemExit(f"{missing_meta} candidate charts have no metadata")

    mset = meta.set_index("beatmap_id")["beatmapset_id"]
    csum = meta.set_index("beatmap_id")["checksum"]

    def charts(split: str) -> set[int]:
        return set(int(x) for x in df.loc[df.split == split, "beatmap_id"])

    val_ids, test_ids, train_ids = charts("val"), charts("test"), charts("train")
    val_sets = set(mset.reindex(sorted(val_ids)).dropna().astype("int64"))
    test_sets = set(mset.reindex(sorted(test_ids)).dropna().astype("int64"))
    val_csum = set(csum.reindex(sorted(val_ids)).dropna())
    test_csum = set(csum.reindex(sorted(test_ids)).dropna())

    clean = pool[~pool.beatmapset_id.isin(val_sets | test_sets)
                 & ~pool.checksum.isin(val_csum | test_csum)].copy()
    direct_val = len(set(cand) & val_ids)
    direct_test = len(set(cand) & test_ids)
    print(f"[prep] candidates={len(cand)} clean={len(clean)} "
          f"direct_val_hits={direct_val} direct_test_hits={direct_test}", flush=True)

    # ---- parse QA against the local .osu cache ----------------------------
    store = ChartStore(args.osu_dir)
    on_disk = set(store.ids)
    clean_ids_all = [int(x) for x in clean.beatmap_id]
    missing_disk = sorted(set(clean_ids_all) - on_disk)
    clean_ids = [c for c in clean_ids_all if c in on_disk]
    n_frames, bad_parse, short = {}, [], []
    tq = time.time()
    for i, cid in enumerate(clean_ids, 1):
        try:
            _, nf = parse_chart(str(store.path(cid)), frame_hz)
        except (ChartError, OSError, ValueError) as exc:
            bad_parse.append({"chart_id": cid, "error": str(exc)[:120]})
            continue
        n_frames[cid] = int(nf)
        if nf < max(window_frames, frame_hz):
            short.append({"chart_id": cid, "n_frames": int(nf)})
        if i % 2000 == 0:
            print(f"[prep] parse {i}/{len(clean_ids)} ({time.time()-tq:.0f}s)", flush=True)
    usable = [c for c in clean_ids if c in n_frames and n_frames[c] >= frame_hz]
    print(f"[prep] on_disk={len(clean_ids)} missing_on_disk={len(missing_disk)} "
          f"bad={len(bad_parse)} short_lt_1s={len(short)} usable={len(usable)}", flush=True)
    if not usable:
        raise SystemExit("no usable charts after parse QA")
    (root / "clean_ids.txt").write_text("".join(f"{c}\n" for c in usable), encoding="utf-8")

    # ---- shared init + plans ---------------------------------------------
    per_epoch = (len(usable) // int(args.batch_size)) * int(args.batch_size)
    plans, hashes = {}, {}
    for seed in seeds:
        seed_all(seed)
        model = Data2VecModel(cfg)
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
              if k.startswith(("conv.", "student.")) or k == "mask_emb"}
        torch.save({"model": sd, "cfg": cfg, "seed": seed},
                   root / "init" / f"seed{seed}.pt")
        print(f"[prep] init seed={seed} keys={len(sd)}", flush=True)
        rows = []
        for epoch in range(int(args.epochs)):
            rng = np.random.default_rng(seed * 7919 + epoch)
            order = rng.permutation(np.asarray(usable, dtype=np.int64))[:per_epoch]
            for i, cid in enumerate(order.tolist()):
                hi = max(0, n_frames[cid] - window_frames)
                start = int(rng.integers(0, hi + 1)) if hi > 0 else 0
                rows.append({"epoch": epoch, "step": epoch * per_epoch + i,
                             "chart_id": int(cid), "start": start,
                             "valid_len": int(min(window_frames, n_frames[cid] - start))})
        path = root / "plan" / f"seed{seed}.jsonl"
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        plans[seed] = rows
        hashes[seed] = sha256_file(path)
        print(f"[prep] plan seed={seed} rows={len(rows)} steps={len(rows)//int(args.batch_size)} "
              f"sha={hashes[seed][:16]}", flush=True)

    # ---- RECON target statistics from the seed-0 first-epoch windows ------
    stats = None
    if not args.skip_target_stats and plans:
        epoch0 = [r for r in plans[seeds[0]] if r["epoch"] == 0]
        sigma = float(cfg["data"]["gaussian_sigma_ms"])
        s1 = np.zeros(spec.n_channels, dtype=np.float64)
        s2 = np.zeros(spec.n_channels, dtype=np.float64)
        nfr = 0
        t1 = time.time()
        for i, r in enumerate(epoch0, 1):
            cid, start = r["chart_id"], r["start"]
            path = store.path(cid)
            events, _ = parse_chart(str(path), frame_hz)
            win = build_window(events, start, window_frames, frame_hz, sigma)
            attrs = parse_attributes(path, frame_hz)
            blk = build_attribute_window(attrs, start, window_frames, frame_hz, spec, sigma)
            arr = np.concatenate([win, blk], axis=0).astype(np.float64)[:, : r["valid_len"]]
            s1 += arr.sum(axis=1)
            s2 += (arr * arr).sum(axis=1)
            nfr += arr.shape[1]
            if i % 2000 == 0:
                print(f"[prep] stats {i}/{len(epoch0)} ({time.time()-t1:.0f}s)", flush=True)
        mean = s1 / max(1, nfr)
        var = np.maximum(0.0, s2 / max(1, nfr) - mean * mean)
        stats = {"mean": mean.tolist(), "std": np.sqrt(var).tolist(),
                 "n_frames": int(nfr), "n_windows": len(epoch0),
                 "source": "seed0_epoch0_plan"}
        (root / "target_stats.json").write_text(json.dumps(stats, indent=1) + "\n",
                                                encoding="utf-8")
        print(f"[prep] target stats frames={nfr} mean[:4]={np.round(mean[:4], 4).tolist()} "
              f"std[:4]={np.round(np.sqrt(var)[:4], 4).tolist()}", flush=True)

    # ---- val_cal / val_gate by stable player hash -------------------------
    val = df[df.split == "val"]
    def side(p: int) -> str:
        h = int(hashlib.md5(str(p).encode()).hexdigest(), 16)
        return "cal" if (h % 10000) / 10000.0 < float(args.val_frac) else "gate"
    sides = {int(p): side(int(p)) for p in val.player_id_base.unique()}
    val_split = {s: sorted(p for p, v in sides.items() if v == s) for s in ("cal", "gate")}
    (root / "val_split.json").write_text(json.dumps(val_split) + "\n", encoding="utf-8")
    vg = val[val.player_id_base.isin(set(val_split["gate"]))]
    vc = val[val.player_id_base.isin(set(val_split["cal"]))]
    print(f"[prep] val_cal players={len(val_split['cal'])} rows={len(vc)} | "
          f"val_gate players={len(val_split['gate'])} rows={len(vg)}", flush=True)

    # ---- QA + lock --------------------------------------------------------
    st = split_stats(df, [])
    qa = {
        "split_table": str(args.split_table), "meta": str(args.meta),
        "candidate_ids": str(args.candidate_ids), "config": str(args.config),
        "candidates": len(cand), "clean_before_parse": len(clean_ids_all),
        "clean_after_parse": len(usable), "missing_on_disk": missing_disk[:50],
        "n_missing_on_disk": len(missing_disk),
        "bad_parse": bad_parse[:20], "n_bad_parse": len(bad_parse),
        "short_charts": short[:20], "n_short": len(short),
        "direct_val_hits": direct_val, "direct_test_hits": direct_test,
        "val_sets": len(val_sets), "test_sets": len(test_sets),
        "val_test_set_overlap": len(val_sets & test_sets),
        "split_stats": st,
        "val_cal": {"players": len(val_split["cal"]), "rows": int(len(vc)),
                    "comparisons": int(sum(l * (l - 1) // 2 for l in vc.groupby("player_id").size()))},
        "val_gate": {"players": len(val_split["gate"]), "rows": int(len(vg)),
                     "comparisons": int(sum(l * (l - 1) // 2 for l in vg.groupby("player_id").size()))},
        "ssl_val_chart_overlap": len(set(usable) & val_ids),
        "ssl_test_chart_overlap": len(set(usable) & test_ids),
        "ssl_val_set_overlap": len(set(mset.reindex(sorted(set(usable))).dropna().astype("int64")) & val_sets),
        "ssl_test_set_overlap": len(set(mset.reindex(sorted(set(usable))).dropna().astype("int64")) & test_sets),
        "per_epoch_windows": per_epoch, "epochs": int(args.epochs),
        "steps_total": per_epoch * int(args.epochs) // int(args.batch_size),
        "plan_sha256": {str(k): v for k, v in hashes.items()},
        "window_frames": window_frames, "frame_hz": frame_hz,
        "target_stats": stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (root / "data_qa.json").write_text(json.dumps(qa, indent=1) + "\n", encoding="utf-8")
    try:
        diff = subprocess.check_output(["git", "-C", str(ROOT), "diff"], text=True)
    except Exception:
        diff = ""
    lock = {
        "git_rev": git_rev(ROOT), "git_diff_sha256": sha256_text(diff),
        "config_sha256": sha256_file(Path(args.config)),
        "split_sha256": sha256_file(Path(args.split_table)),
        "meta_sha256": sha256_file(Path(args.meta)),
        "candidate_sha256": sha256_file(Path(args.candidate_ids)),
        "clean_ids_sha256": sha256_file(root / "clean_ids.txt"),
        "plan_sha256": {str(k): v for k, v in hashes.items()},
        "init_sha256": {str(s): sha256_file(root / "init" / f"seed{s}.pt") for s in seeds},
        "target_stats_sha256": sha256_file(root / "target_stats.json")
        if (root / "target_stats.json").exists() else None,
        "args": vars(args),
    }
    (root / "lock.json").write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8")
    print(f"[prep] done in {time.time()-t0:.0f}s -> {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
