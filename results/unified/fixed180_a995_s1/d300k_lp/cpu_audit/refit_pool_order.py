"""Compare where to pool with a frozen, common D300k window cache."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from eval_d_ext5_fixed180 import fit_beta, fit_bt, rows_for, within_player_pairs
from fit_charthead_lp import ChartHead, load_win
from compare_stacks import EXTERNAL, score_records


def load_data(split_table, cache, name):
    u, notes, chart_index, ids = load_win(cache / f"win_{name}.npz")
    den = torch.zeros(len(ids)).index_add_(0, chart_index, notes)
    assert (den > 0).all()
    mean = torch.zeros(len(ids), u.shape[1]).index_add_(
        0, chart_index, u * notes[:, None],
    ) / den[:, None]
    charts = pd.DataFrame({"beatmap_id": ids})
    pairs = within_player_pairs(rows_for(split_table, name, charts))
    return u, notes, chart_index, den, F.normalize(mean, dim=-1), charts, pairs


def scores(head, data, order):
    u, notes, chart_index, den, mean, _, _ = data
    if order == "pool_first":
        return head(mean).clamp_min(0)
    window_scores = head(u).clamp_min(0)
    return torch.zeros(len(den)).index_add_(0, chart_index, notes * window_scores) / den


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--train-pairs", type=int, default=1_000_000)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    split_table = pd.read_parquet(args.split)
    tr, va, te = (load_data(split_table, args.cache, name) for name in ("train", "val", "test"))
    i, j, labels, _, _ = tr[-1]
    chosen = np.random.default_rng(0).choice(len(i), min(len(i), args.train_pairs), replace=False)
    i, j = torch.from_numpy(i[chosen]), torch.from_numpy(j[chosen])
    y = torch.from_numpy(labels[chosen].astype(np.float32))
    iv, jv, yv, wv, _ = va[-1]
    it, jt, yt, wt, _ = te[-1]
    checkpoint = torch.load(args.native, map_location="cpu", weights_only=False)
    state = checkpoint["head"]
    dimension = state["norm.weight"].numel()
    hidden = state["net.0.weight"].shape[0]
    dropout = float((checkpoint.get("args") or {}).get("dropout", 0.1))
    del checkpoint

    exts = pd.read_parquet(args.external).set_index(["split", "beatmap_id"])
    ext_val, ext_test = (
        exts.loc[name, EXTERNAL].reindex(data[-2].beatmap_id).to_numpy()
        for name, data in (("val", va), ("test", te))
    )
    assert np.isfinite(ext_val).all() and np.isfinite(ext_test).all()
    result = {
        "train_pairs": len(chosen), "val_pairs": len(yv), "test_pairs": len(yt),
        "steps": args.steps, "threads": args.threads, "seed": 0,
        "comparison": "Common per-window L2-normalized D300k vectors with judgement weights; ReLU applied after the same ChartHead.",
        "models": {},
    }
    for order in ("pool_first", "head_first"):
        torch.manual_seed(0)
        head = ChartHead(dimension, hidden, dropout)
        head.load_state_dict(state)
        optimizer = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
        best = None
        for step in range(1, args.steps + 1):
            head.train()
            optimizer.zero_grad()
            d = scores(head, tr, order)
            objective = F.binary_cross_entropy_with_logits(d[j] - d[i], y)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            if step % 10 and step != args.steps:
                continue
            head.eval()
            with torch.no_grad():
                dv = scores(head, va, order).numpy().astype(float)
            beta = fit_beta(dv, iv, jv, yv, wv)
            val, _ = score_records(dv, iv, jv, yv, wv, beta)
            print(order, step, f"train={objective.item():.6f} val={val['record_nll']:.6f}", flush=True)
            if best is None or val["record_nll"] < best[0]:
                best = (val["record_nll"], step, {k: v.clone() for k, v in head.state_dict().items()})
        val_nll, step, weights = best
        head.load_state_dict(weights)
        with torch.no_grad():
            dv = scores(head, va, order).numpy().astype(float)
            dt = scores(head, te, order).numpy().astype(float)
        beta = fit_beta(dv, iv, jv, yv, wv)
        test, _ = score_records(dt, it, jt, yt, wt, beta)

        xv = np.column_stack((dv, ext_val))
        xt = np.column_stack((dt, ext_test))
        mean, std = xv.mean(0), xv.std(0)
        xv, xt = (xv - mean) / std, (xt - mean) / std
        stack_weights, _ = fit_bt(xv, iv, jv, yv, wv)
        sv, st = xv @ stack_weights, xt @ stack_weights
        stack_beta = fit_beta(sv, iv, jv, yv, wv)
        test_ext5, _ = score_records(st, it, jt, yt, wt, stack_beta)
        result["models"][order] = {
            "selected_step": step, "val_record_nll": val_nll, "test": test,
            "test_ext5": test_ext5, "beta": beta, "ext5_beta": stack_beta,
        }
        print(order, result["models"][order], flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
