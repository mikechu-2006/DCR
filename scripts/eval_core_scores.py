#!/usr/bin/env python
"""Evaluate saved per-chart scores on the fixed180 P4 record-weighted pairs."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO)); sys.path.insert(0, str(_REPO / "scripts")); sys.path.insert(0, str(_REPO / "data2vec_main"))
from fit_core_readout import pair_arrays, fit_beta, metrics  # noqa


def load(path, split=None):
    d = pd.read_parquet(path)
    if "score" in d.columns:
        d = d.rename(columns={"score": "x"})
    if split is not None and "split" in d.columns:
        d = d[d["split"] == split]
    d = d[["beatmap_id", "x"]].dropna().drop_duplicates("beatmap_id")
    d["beatmap_id"] = d["beatmap_id"].astype(int)
    return d.set_index("beatmap_id")["x"]


def eval_pair(val_path, test_path, split_df):
    out = {}
    val = val_path if isinstance(val_path, pd.Series) else load(str(val_path), "val")
    test = test_path if isinstance(test_path, pd.Series) else load(str(test_path), "test")
    for s, sc in (("val", val), ("test", test)):
        df = split_df[split_df["split"] == s].copy()
        ids = sorted(sc.index.tolist())
        cidx = {b: i for i, b in enumerate(ids)}
        ia, ib, y, w, pp = pair_arrays(df, cidx, 0, 0)
        x = sc.reindex(ids).to_numpy(np.float32)
        beta, _ = fit_beta(x, ia, ib, y, w) if s == "val" else (out["val"]["beta"], None)
        out[s] = metrics(x, ia, ib, y, w, pp, beta)
    return out


def main():
    root = Path(sys.argv[1])
    split_df = pd.read_parquet(root / "data/processed/step1_h4c_fixed180_a995_split.parquet")
    arms = {
        "mean": (root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/mean/scores_mean.parquet", None),
        "transformer": (root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/finetune_eval/scores_transformer.parquet", None),
        "e0_mean": (root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e0_mean_val.parquet",
                    root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e0_mean_test.parquet"),
        "e0_threshold": (root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e0_threshold_val.parquet",
                         root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e0_threshold_test.parquet"),
        "e2_mean": (root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e2_mean_val.parquet",
                    root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e2_mean_test.parquet"),
        "e2_threshold": (root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e2_threshold_val.parquet",
                         root / "results/d2v_e1_e3/h4c/a20d/whole_chart_core_pooling/s1/history_core_fixed180/x_e2_threshold_test.parquet"),
    }
    res = {}
    for name, (v, t) in arms.items():
        if t is None:
            val = load(v, "val"); test = load(v, "test")
            res[name] = eval_pair(val, test, split_df)
        else:
            res[name] = eval_pair(v, t, split_df)
        r = res[name]
        print(f"{name:14s} val rec={r['val']['record']:.6f} pair={r['val']['pair']:.6f} | "
              f"test rec={r['test']['record']:.6f} pair={r['test']['pair']:.6f} "
              f"macro={r['test']['macro']:.6f} n={r['test']['n']}")
    out = Path(sys.argv[2])
    out.write_text(json.dumps(res, indent=1) + "\n")
    print("WROTE", out)


if __name__ == "__main__":
    main()
