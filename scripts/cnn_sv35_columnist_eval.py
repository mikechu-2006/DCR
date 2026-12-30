"""Evaluate Columnist, Sunny, official star, H60 and DCR on the P4/SV35 test."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dcr import cnn_p4 as p4
from scripts.master_table_fixed180 import player_spearman
from scripts.cnn_sv35_length import account_intervals


ROOT = p4.RUN_DIR


def read_map(path, column, split=None):
    frame = pd.read_csv(path)
    if split is not None:
        frame = frame.loc[frame["split"] == split]
    return {int(k): float(v) for k, v in zip(frame["beatmap_id"], frame[column])}


def vector(id_to_score, ids):
    out = np.full(len(ids), np.nan, dtype=np.float64)
    for i, bid in enumerate(ids):
        if int(bid) in id_to_score:
            out[i] = id_to_score[int(bid)]
    return out


def metrics(d, ids, ds, chart_set):
    mask_chart = np.isin(ids, list(chart_set))
    mask = mask_chart[ds.ia] & mask_chart[ds.ib]
    pred = (np.sign(d[ds.ib] - d[ds.ia]) + 1) / 2
    acc = float(np.average(pred[mask] == ds.y[mask], weights=ds.weight[mask]))
    rows = ds.rows.loc[ds.rows["beatmap_id"].isin(chart_set)]
    rho, _ = player_spearman(d, rows, ds.pos)
    return dict(acc=acc, rho_lw=float(rho), pairs=int(mask.sum()), charts=int(mask_chart.sum()))


def rho_accounts(d, ds, chart_set):
    """Per-account chart-count weights and mean within-period Spearman."""
    rows = ds.rows.loc[ds.rows["beatmap_id"].isin(chart_set)]
    num, den = {}, {}
    for _, g in rows.groupby("player_id", sort=False):
        idx = np.array([ds.pos[int(b)] for b in g["beatmap_id"]])
        loss = g["loss"].to_numpy()
        ok = np.isfinite(d[idx]) & np.isfinite(loss)
        if ok.sum() < 10:
            continue
        rho = spearmanr(d[idx][ok], loss[ok]).statistic
        if not np.isfinite(rho):
            continue
        base = int(g["player_id_base"].iloc[0])
        w = int(ok.sum())
        num[base] = num.get(base, 0.0) + w * float(rho)
        den[base] = den.get(base, 0) + w
    accounts = np.array(sorted(num), dtype=np.int64)
    weights = np.array([den[a] for a in accounts], dtype=np.float64)
    means = np.array([num[a] / den[a] for a in accounts], dtype=np.float64)
    return accounts, weights, means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--columnist", default=str(ROOT / "columnist/test_scores.csv"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = p4.evaluation("test")
    ids = np.asarray(ds.ids)
    columnist = read_map(args.columnist, "difficulty")
    sunny = read_map(ROOT / "length/reference/scores.csv", "Sunny", "test")
    dcr = read_map(ROOT / "length/reference/scores.csv", "DCR", "test")
    star = read_map(Path("results/report/chart_scores.csv"), "star", "test")

    h60 = []
    for seed in (0, 1, 2):
        path = ROOT / "gap_order/S24/front_scales/test/H60" / str(seed) / "test_scores.csv"
        frame = pd.read_csv(path)
        h60.append({int(k): float(v) for k, v in zip(frame["beatmap_id"], frame["score"])})
    h60 = {bid: float(np.mean([h[bid] for h in h60])) for bid in h60[0]}

    labels = pd.read_csv(ROOT / "columnist/columnist_charts.csv")
    label_set = set(labels["beatmap_id"].astype(int))
    common = set(columnist) & set(map(int, ids))
    not_labels = common - label_set
    in_labels = common & label_set

    print("test charts", len(ids), "pairs", len(ds.y))
    print("columnist scored", len(columnist), "common", len(common))
    print("in public Columnist labels", len(in_labels), "not in labels", len(not_labels))
    print("missing", sorted(set(map(int, ids)) - common))

    methods = {
        "H60": vector(h60, ids),
        "Columnist": vector(columnist, ids),
        "Sunny": vector(sunny, ids),
        "Star": vector(star, ids),
        "DCR": vector(dcr, ids),
    }
    for name, d in methods.items():
        missing = np.isnan(d).sum()
        print(name, "missing score", int(missing))

    subsets = {
        "all_test": set(map(int, ids)),
        "common": common,
        "not_in_columnist_labels": not_labels,
        "in_columnist_labels": in_labels,
    }
    result = {"test_charts": len(ids), "test_pairs": len(ds.y),
              "columnist_scored": len(columnist), "common_charts": len(common),
              "in_labels": len(in_labels), "not_in_labels": len(not_labels),
              "missing_columnist": sorted(set(map(int, ids)) - common),
              "subsets": {}}
    for key, chart_set in subsets.items():
        if not chart_set:
            continue
        mask_chart = np.isin(ids, list(chart_set))
        mask = mask_chart[ds.ia] & mask_chart[ds.ib]
        out = {"charts": len(chart_set), "pairs": int(mask.sum()), "metrics": {}}
        values = {}
        rho_values = {}
        for name, d in methods.items():
            if np.isnan(d[ds.ia[mask]]).any() or np.isnan(d[ds.ib[mask]]).any():
                continue
            out["metrics"][name] = metrics(d, ids, ds, chart_set)
            pred = (np.sign(d[ds.ib] - d[ds.ia]) + 1) / 2
            values[name] = (pred[mask] == ds.y[mask]).astype(np.float64)
            rho_values[name] = rho_accounts(d, ds, chart_set)
        if len(values) >= 2:
            pairs = [(a, b) for a in values for b in values if a < b]
            out["acc95"] = account_intervals(
                ds.account[mask], ds.weight[mask], values, pairs, 2000)
            # rho_lw is a weighted mean over player periods; aggregate to accounts.
            accounts = np.unique(np.concatenate([v[0] for v in rho_values.values()]))
            weights = {}
            means = {}
            for name, (a, w, m) in rho_values.items():
                idx = np.searchsorted(a, accounts)
                miss = (idx >= len(a)) | (a[np.minimum(idx, len(a) - 1)] != accounts)
                ww = np.zeros(len(accounts), np.float64)
                mm = np.zeros(len(accounts), np.float64)
                valid = ~miss
                ww[valid] = w[valid]
                mm[valid] = m[valid]
                weights[name] = ww
                means[name] = mm
                expected = out["metrics"][name]["rho_lw"]
                got = float(np.sum(ww * mm) / np.sum(ww)) if np.sum(ww) else float("nan")
                assert abs(got - expected) < 1e-10, (name, got, expected)
            reference = next(iter(weights.values()))
            for ww in weights.values():
                assert np.array_equal(reference, ww), "account weights differ between methods"
            out["rho95"] = account_intervals(
                np.arange(len(accounts)), reference, means, pairs, 2000)
        result["subsets"][key] = out
        print("\n", key, out["charts"], out["pairs"])
        for name, m in out["metrics"].items():
            print(f"  {name:10s} acc={m['acc']*100:.3f}% rho_lw={m['rho_lw']:.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
