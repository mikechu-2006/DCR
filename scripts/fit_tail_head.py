#!/usr/bin/env python
"""T0 baseline: frozen pretrained U CLS + chart stats + linear BT tail head.

x_C = w^T cls_C + b^T g_C,  g = [log_seconds, log_notes, empty_frac]

This is the "tail readout only" baseline: the upper Transformer is frozen and
only the tail linear head is trained.  It is NOT the full T fine-tune.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from fit_core_readout import pair_arrays, fit_beta, metrics  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix-cache", default="data/processed/h4c_a20d_prefix_states")
    ap.add_argument("--readout", default="tail",
                    choices=["tail", "tail_g", "tail_hbar", "cls", "cls_g", "cls_hbar", "all"])
    ap.add_argument("--split-table", default="data/processed/step1_h4c_fixed180_a995_split.parquet")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fit-pairs", type=int, default=2_000_000)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    return ap.parse_args(argv)


def load_split(root: Path, split: str, readout: str):
    d = pd.read_parquet(root / split / "charts.parquet")
    d = d.drop_duplicates("beatmap_id").sort_values("beatmap_id").reset_index(drop=True)
    cls = np.stack([np.asarray(x, np.float32) for x in d["cls"]])
    tail = np.stack([np.asarray(x, np.float32) for x in d["tail"]]) if "tail" in d.columns else None
    hbar = np.stack([np.asarray(x, np.float32) for x in d["hbar"]]) if "hbar" in d.columns else None
    g = d[["log_seconds", "log_notes", "empty_frac"]].to_numpy(np.float32)
    parts = []
    if readout in ("tail", "tail_g", "tail_hbar", "all"):
        if tail is None:
            raise SystemExit("charts.parquet has no tail column; rerun extract_tail_features.py")
        parts.append(tail)
    if readout in ("tail_hbar", "cls_hbar", "all"):
        if hbar is None:
            raise SystemExit("charts.parquet has no hbar column")
        parts.append(hbar)
    if readout in ("cls", "cls_g", "cls_hbar", "all"):
        parts.append(cls)
    if readout != "tail":
        parts.append(g)
    X = np.concatenate(parts, axis=1)
    ids = d["beatmap_id"].to_numpy(np.int64)
    return ids, X


def fit_head(X, ia, ib, y, w, lam, max_iter, device):
    Xt = torch.as_tensor(X, device=device)
    ia_t = torch.as_tensor(ia, device=device)
    ib_t = torch.as_tensor(ib, device=device)
    y_t = torch.as_tensor(y, device=device)
    w_t = torch.as_tensor(w, device=device)
    theta = torch.zeros(X.shape[1], device=device, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=max_iter, history_size=10,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logit = Xt[ib_t] @ theta - Xt[ia_t] @ theta
        loss = (w_t * F.binary_cross_entropy_with_logits(logit, y_t, reduction="none")).sum() / w_t.sum()
        loss = loss + lam * (theta @ theta)
        loss.backward()
        return loss

    opt.step(closure)
    return theta.detach().cpu().numpy()


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    split_df = pd.read_parquet(args.split_table)
    data = {}
    for split in ("train", "val", "test"):
        ids, X = load_split(Path(args.prefix_cache), split, args.readout)
        data[split] = (ids, X)
        print(f"[T0] {split} charts={len(ids)} dim={X.shape[1]}", flush=True)
    id_to_row = {int(b): i for i, b in enumerate(data["train"][0])}
    tr = split_df[split_df.split == "train"]
    ia, ib, y, w, pp = pair_arrays(tr, id_to_row, args.fit_pairs, args.seed)
    print(f"[T0] train pairs {len(y)}", flush=True)
    theta = fit_head(data["train"][1], ia, ib, y, w, args.lam, args.max_iter, device)
    out_json = {"args": vars(args), "theta_norm": float(np.linalg.norm(theta)), "scores": {}}
    for split in ("val", "test"):
        ids, X = data[split]
        idx = {int(b): i for i, b in enumerate(ids)}
        tab = split_df[split_df.split == split]
        ia_s, ib_s, y_s, w_s, pp_s = pair_arrays(tab, idx, 0, args.seed)
        x = X @ theta
        if split == "val":
            beta, _ = fit_beta(x, ia_s, ib_s, y_s, w_s)
            out_json["scores"]["val"] = metrics(x, ia_s, ib_s, y_s, w_s, pp_s, beta)
            out_json["scores"]["val"]["beta"] = float(beta)
        else:
            beta = out_json["scores"]["val"]["beta"]
            out_json["scores"]["test"] = metrics(x, ia_s, ib_s, y_s, w_s, pp_s, beta)
            out_json["scores"]["test"]["beta"] = float(beta)
        pd.DataFrame({"beatmap_id": ids, "x": x}).to_parquet(out / f"x_T0_{split}.parquet", index=False)
        print(f"[T0] {split} {out_json['scores'][split]}", flush=True)
    (out / "metrics_T0.json").write_text(json.dumps(out_json, indent=1) + "\n")
    np.save(out / "w_T0.npy", theta.astype(np.float32))
    print(f"[T0] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
