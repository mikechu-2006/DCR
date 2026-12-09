#!/usr/bin/env python
"""Evaluate a saved fine-tune checkpoint with the frozen 10-head ensemble.

Works from encoder.pt alone (no optimizer state needed), so it can recover a
milestone whose state.pt was truncated.  Writes the same files the trainer would:
zval.npz, scores_{val,test}.parquet, metrics_{val,test}.json and the ensemble
variants metrics_{val,test}_ens.json.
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    M.add_common(ap)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--heads", type=int, default=10)
    a = ap.parse_args(argv)
    M.resolve_spec(a)
    tr = M.Trainer(a)
    dev = tr.device
    d = tr.out / f"step_{a.step:06d}"
    ck = torch.load(d / "top4_ft" / "encoder.pt", map_location="cpu", weights_only=False)
    tr.enc_f.load_state_dict(ck["model"], strict=True)
    if ck.get("head") is not None and tr.head_f is not None:
        tr.head_f.load_state_dict(ck["head"], strict=True)
    heads = M.load_head_ensemble(Path(a.head_dir), int(a.heads), dev)
    ia, ib, y, w, pp = tr.pairs_val
    it, jt, yt, wt, ppt = tr.pairs_test
    arm = d / "top4_ft"
    arm.mkdir(parents=True, exist_ok=True)
    zval, sval, uval = M.score_bids(tr.graph_f, "val", tr.segs.ids["val"], tr.loader,
                                    int(a.eval_mb_tokens), int(a.eval_chunk), dev, tr.nch, tr.segs)
    np.savez_compressed(arm / "zval.npz", ids=np.asarray(tr.segs.ids["val"], np.int64),
                        z=zval, u=uval)
    x = sval.astype(np.float64)
    pd.DataFrame({"beatmap_id": np.asarray(tr.segs.ids["val"], np.int64), "x": x}).to_parquet(
        arm / "scores_val.parquet", index=False)
    beta, _ = M.fit_beta(x, ia, ib, y, w)
    mv = M.metrics(x, ia, ib, y, w, pp, beta)
    M.write_json(arm / "metrics_val.json", mv)
    ev = tr.ens_score(zval)
    betae, _ = M.fit_beta(ev, ia, ib, y, w)
    mve = M.metrics(ev, ia, ib, y, w, pp, betae)
    M.write_json(arm / "metrics_val_ens.json", mve)
    pd.DataFrame({"beatmap_id": np.asarray(tr.segs.ids["val"], np.int64), "x": ev}).to_parquet(
        arm / "scores_val_ens.parquet", index=False)

    ztest, stest, utest = M.score_bids(tr.graph_f, "test", tr.segs.ids["test"], tr.loader,
                                      int(a.eval_mb_tokens), int(a.eval_chunk), dev, tr.nch, tr.segs)
    xt = stest.astype(np.float64)
    pd.DataFrame({"beatmap_id": np.asarray(tr.segs.ids["test"], np.int64), "x": xt}).to_parquet(
        arm / "scores_test.parquet", index=False)
    mt = M.metrics(xt, it, jt, yt, wt, ppt, beta)
    M.write_json(arm / "metrics_test.json", mt)
    et = tr.ens_score(ztest)
    mte = M.metrics(et, it, jt, yt, wt, ppt, betae)
    M.write_json(arm / "metrics_test_ens.json", mte)
    pd.DataFrame({"beatmap_id": np.asarray(tr.segs.ids["test"], np.int64), "x": et}).to_parquet(
        arm / "scores_test_ens.parquet", index=False)
    summary = {"step": int(a.step), "single": {"val": mv, "test": mt, "beta": beta},
               "ens": {"val": mve, "test": mte, "beta": betae}}
    M.write_json(d / "eval_ens.json", summary)
    M.log(f"step={a.step} single val={mv['record']:.6f} test={mt['record']:.6f} | "
          f"ens val={mve['record']:.6f} test={mte['record']:.6f}")
    tr.loader.close()
    return summary


if __name__ == "__main__":
    main()
    raise SystemExit(0)
