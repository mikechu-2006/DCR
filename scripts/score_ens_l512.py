#!/usr/bin/env python
"""Score fine-tuned L512 representations with the frozen 10-head B ensemble.

Official readout for the 2026-12-08 plan: every encoder is scored by the ten
archived B heads (s00-s09, frozen), per-chart scores are averaged, beta is fitted
on val and frozen for test.  Encoder-level comparison only - the co-adapted head
is reported separately by the trainer.

  python scripts/score_ens_l512.py --steps 0,50,100,200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finetune_l512_bt as M  # noqa: E402


def ens_scores(z: np.ndarray, w, mu, sd, heads, device) -> np.ndarray:
    zt = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).to(device)
    u = zt / zt.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    zh = (u - mu) / sd
    base = (zh * w).sum(-1)
    f = 0.0
    with torch.no_grad():
        for h in heads:
            f = f + h(zh, zh)
    return (base + f / len(heads)).cpu().numpy().astype(np.float64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    M.add_common(ap)
    ap.add_argument("--steps", default="0,50,100,200")
    ap.add_argument("--heads", type=int, default=10)
    a = ap.parse_args(argv)
    M.resolve_spec(a)
    tr = M.Trainer(a)
    dev = tr.device
    hd = Path(a.head_dir)
    heads = []
    for k in range(int(a.heads)):
        ck = torch.load(hd / f"B/s{k:02d}/head.pt", map_location="cpu", weights_only=False)
        h = M.ResidualArm(512, 128, use_h=False, use_f=True)
        h.load_state_dict(ck["state_dict"], strict=True)
        heads.append(h.to(dev).eval())
    log = M.log
    out = tr.out / "ens"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"heads": int(a.heads), "steps": {}}
    ia, ib, y, w, pp = tr.pairs_val
    it, jt, yt, wt, ppt = tr.pairs_test
    steps = [int(s) for s in str(a.steps).split(",") if s.strip() != ""]
    for step in steps:
        if step > 0:
            tr.load_checkpoint(step)
        d = tr.out / f"step_{step:06d}"
        zpath = d / "top4_ft" / "zval.npz"
        if zpath.exists():
            zval = np.load(zpath)["z"]
        else:
            zval = M.score_bids(tr.graph_f, "val", tr.segs.ids["val"], tr.loader,
                                int(a.eval_mb_tokens), int(a.eval_chunk), dev, tr.nch, tr.segs)[0]
        ztest = M.score_bids(tr.graph_f, "test", tr.segs.ids["test"], tr.loader,
                             int(a.eval_mb_tokens), int(a.eval_chunk), dev, tr.nch, tr.segs)[0]
        sv = ens_scores(zval, tr.w, tr.mu, tr.sd, heads, dev)
        st = ens_scores(ztest, tr.w, tr.mu, tr.sd, heads, dev)
        beta, _ = M.fit_beta(sv, ia, ib, y, w)
        mv = M.metrics(sv, ia, ib, y, w, pp, beta)
        mt = M.metrics(st, it, jt, yt, wt, ppt, beta)
        sdir = out / f"step_{step:06d}"
        sdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"beatmap_id": np.asarray(tr.segs.ids["val"], np.int64), "x": sv}).to_parquet(
            sdir / "scores_val.parquet", index=False)
        pd.DataFrame({"beatmap_id": np.asarray(tr.segs.ids["test"], np.int64), "x": st}).to_parquet(
            sdir / "scores_test.parquet", index=False)
        M.write_json(sdir / "metrics.json", {"val": mv, "test": mt, "beta": beta})
        summary["steps"][step] = {"val": mv, "test": mt, "beta": float(beta)}
        log(f"ens step={step}: val={mv['record']:.6f} test={mt['record']:.6f} beta={beta:.4f}")
        del zval, ztest, sv, st
    M.write_json(out / "summary.json", summary)
    tr.loader.close()
    return summary


if __name__ == "__main__":
    main()
    raise SystemExit(0)
