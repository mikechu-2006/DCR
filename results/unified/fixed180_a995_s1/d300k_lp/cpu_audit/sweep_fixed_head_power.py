"""Sweep the power mean while holding a fitted window head fixed."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

p = Path.cwd()
sys.path.insert(0, str(p / "results/unified/fixed180_a995_s1/d300k_lp/cpu_audit"))
from compare_stacks import EXTERNAL, score_records
from eval_d_ext5_fixed180 import (
    bootstrap_delta,
    fit_beta,
    fit_bt,
    rows_for,
    within_player_pairs,
)
from fit_charthead_lp import ChartHead, load_win

parser = argparse.ArgumentParser()
parser.add_argument("--linear-fit", type=Path)
parser.add_argument("--compare-powers", type=int, nargs="*", default=[2, 4, 8])
parser.add_argument("--output", type=Path)
args = parser.parse_args()
torch.set_num_threads(4)
root = p / ".tmp_shared/f180/d300k_bld"
if args.linear_fit:
    fit = json.loads(args.linear_fit.read_text())
    assert fit["power"] == 1 and fit["loss"] == "bt" and fit["n_train_charts"] == 12964
    linear_w = torch.tensor(fit["w"], dtype=torch.float32)
else:
    head = ChartHead(512)
    head.load_state_dict(
        torch.load(root / "head_p1.pt", weights_only=True, map_location="cpu")["head"]
    )
    head.eval()
split = pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet")
ext = pd.read_parquet(
    "results/unified/fixed180_a995_s1/eval_300k/scores_d_ext5.parquet"
)
meta = (
    pd.read_csv(
        "data/processed/beatmap_meta_full.csv", usecols=["beatmap_id", "beatmapset_id"]
    )
    .drop_duplicates("beatmap_id")
    .set_index("beatmap_id")
    .beatmapset_id
)
powers = [1, 2, 4, 8]
data = {}
for part in ("val", "test"):
    u, notes, wi, ids = load_win(root / f"win_{part}.npz")
    with torch.no_grad():
        raw = (
            (u @ linear_w + fit["b"] if args.linear_fit else head(u))
            .numpy()
            .astype(np.float64)
        )
    w, idx = notes.numpy().astype(np.float64), wi.numpy()
    s = np.maximum(raw, 0)
    den = np.bincount(idx, w)
    assert (den > 0).all() and len(den) == len(ids)
    charts = pd.DataFrame({"beatmap_id": ids})
    x = charts.merge(
        ext.loc[ext.split == part, ["beatmap_id"] + EXTERNAL],
        on="beatmap_id",
        validate="1:1",
    )[EXTERNAL].to_numpy()
    assert len(x) == len(ids) and np.isfinite(x).all()
    rows = rows_for(split, part, charts)
    ia, ib, y, weights, groups = within_player_pairs(rows)
    ds, peak = {}, {}
    for k in powers:
        terms = w * s**k
        totals = np.bincount(idx, terms)
        max_terms = np.zeros(len(ids))
        np.maximum.at(max_terms, idx, terms)
        ds[k] = np.maximum((totals / den) ** (1 / k), 0 if args.linear_fit else 1e-6)
        positive = totals > 0
        peak[k] = float(np.median(max_terms[positive] / totals[positive]))
    if not args.linear_fit:
        expected = (
            pd.read_parquet(root / f"d_{part}_p1.parquet")
            .set_index("beatmap_id")
            .reindex(ids)
            .d
        )
        assert np.max(np.abs(ds[1] - expected)) < 5e-6
    data[part] = dict(
        ds=ds,
        x=x,
        ia=ia,
        ib=ib,
        y=y,
        w=weights,
        groups=groups,
        rows=rows,
        ids=ids,
        peak=peak,
        zero_window=float(np.mean(raw <= 0)),
        zero_note_weight=float(np.average(raw <= 0, weights=w)),
    )
val, test = data["val"], data["test"]


def evalpart(s, v, b):
    return score_records(s, v["ia"], v["ib"], v["y"], v["w"], b)


def beta(s, v):
    return fit_beta(s, v["ia"], v["ib"], v["y"], v["w"])


head_name = "linear head" if args.linear_fit else "ChartHead"
r = {
    "model": f"archived frozen D300k + {head_name} fitted with p=1 BT; inference power only; same nonnegative window scores",
    "pairs": {k: len(v["y"]) for k, v in data.items()},
    "zero_windows": {k: v["zero_window"] for k, v in data.items()},
    "zero_note_weight": {k: v["zero_note_weight"] for k, v in data.items()},
    "aggregates": {},
}
losses = {}
for k in powers:
    dv, dt = val["ds"][k], test["ds"][k]
    b = beta(dv, val)
    vstat, _ = evalpart(dv, val, b)
    tstat, loss = evalpart(dt, test, b)
    xv, xt = np.column_stack((dv, val["x"])), np.column_stack((dt, test["x"]))
    m, s = xv.mean(0), xv.std(0)
    xv, xt = (xv - m) / s, (xt - m) / s
    wts, _ = fit_bt(xv, val["ia"], val["ib"], val["y"], val["w"])
    sv, st = xv @ wts, xt @ wts
    be = beta(sv, val)
    ev, _ = evalpart(sv, val, be)
    et, le = evalpart(st, test, be)
    r["aggregates"][k] = {
        "val": vstat,
        "test": tstat,
        "val_ext5": ev,
        "test_ext5": et,
        "median_max_window_share_of_lp_sum": {
            part: d["peak"][k] for part, d in data.items()
        },
    }
    losses[k] = (loss, le)
    print(
        k,
        vstat["record_nll"],
        tstat["record_nll"],
        ev["record_nll"],
        et["record_nll"],
        test["peak"][k],
        flush=True,
    )
accounts = (
    test["rows"]
    .groupby("player_id", sort=False)
    .player_id_base.first()
    .to_numpy()[test["groups"]]
)
sets = meta.reindex(test["ids"]).to_numpy()
assert np.isfinite(sets).all()
r["paired_deltas"] = {}
if not args.linear_fit and args.compare_powers:
    r["bootstrap"] = {"clusters": "account x mapset", "reps": 500, "seed": 20261201}
for k in () if args.linear_fit else args.compare_powers:
    for i, label in enumerate(("D", "ext5")):
        delta = losses[k][i] - losses[1][i]
        r["paired_deltas"][f"p{k} minus p1 ({label})"] = {
            "delta": float(np.average(delta, weights=test["w"])),
            "ci95": bootstrap_delta(
                accounts, sets[test["ia"]], sets[test["ib"]], test["w"], delta, reps=500
            ),
        }
print(r["zero_windows"], r["zero_note_weight"], r["paired_deltas"], flush=True)
output_file = (
    "fixed_linear_head_power.json" if args.linear_fit else "fixed_head_power.json"
)
out = (
    args.output
    or p / "results/unified/fixed180_a995_s1/d300k_lp/cpu_audit" / output_file
)
out.write_text(json.dumps(r, indent=2) + "\n")
