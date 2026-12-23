"""Aggregate within-play correlations. Equal-weight charts, bootstrap mapsets."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_sv35_raster as raster
from scripts.cnn_sv35_note_scores import ARMS, MODELS

OUT = p4.RUN_DIR / "personal"


def unit_rank(x):
    r = rankdata(x, axis=0)
    r -= r.mean(axis=0)
    norm = np.linalg.norm(r, axis=0)
    return r / np.where(norm > 0, norm, np.nan)


def residual(v, control):
    z = v - control @ np.linalg.lstsq(control, v, rcond=None)[0]
    n = np.linalg.norm(z)
    return z / n if n > 1e-8 else np.full_like(v, np.nan)


def compare(ev, err, scores, seconds, gate, traces=None):
    # Only full windows from the first onset up to the last onset.
    t, lane, _ = ev.T
    offset = t - t[0]
    bins = offset // (seconds * 1000)
    n = bins[-1]
    count = np.bincount(bins)[:n]
    good = np.isfinite(err)

    def total(x):
        return np.bincount(bins, weights=x)[:n]

    matched = total(good)
    use = (count >= 16) & (matched >= 12)
    if use.sum() < 8:
        return None

    # Per-lane fixed location estimated from this replay only.
    med = np.array([np.median(err[(lane == k) & good]) if np.any((lane == k) & good)
                    else 0.0 for k in range(4)])
    centered = err.astype(float) - med[lane]
    e = np.where(good, centered, 0.)
    denom = np.maximum(matched, 1)
    mean = total(e) / denom
    var = (total(e**2) - denom * mean**2) / np.maximum(denom - 1, 1)
    mae = (total(abs(e)) / denom)[use]
    spread = np.sqrt(np.maximum(var[use], 0))
    penalized = (total(np.where(good, abs(e), float(gate))) / np.maximum(count, 1))[use]
    preds = {name: total(values)[use] / count[use] for name, values in scores.items()}
    nps = count[use] / seconds
    if traces is not None:
        traces.append(dict(t=(t[0] / 1000 + seconds * np.flatnonzero(use)).tolist(),
                           n=count[use].tolist(), matched=matched[use].tolist(),
                           series={k: v.tolist() for k, v in
                                   dict(mae=mae, sd=spread, NPS=nps, **preds).items()}))
    pred = unit_rank(np.column_stack([nps, *preds.values()]))
    measure = unit_rank(np.column_stack([mae, spread, penalized]))
    rho = pred.T @ measure
    out = {"windows": int(use.sum()), "onsets": int(count[use].sum()),
           "match": float(good.mean())}
    for i, name in enumerate(["NPS", *preds]):
        out[name], out[name + "_sd"], out[name + "_penalty"] = rho[i]
    # Exact density matches only. This compares windows within one play,
    # counting a tie in either quantity as half a correct prediction.
    a, b = np.triu_indices(len(nps), 1)
    same = nps[a] == nps[b]
    a, b = a[same], b[same]
    out["pairs"] = len(a)
    if len(a):
        for name, y in preds.items():
            harder = np.sign(y[a] - y[b])
            for label, v in (("", mae), ("_sd", spread)):
                actual = np.sign(v[a] - v[b])
                out["equal_nps_" + name + label] = (harder @ actual / len(a) + 1) / 2
    h = pred[:, 1]
    # Same-order negative control, shifted half the retained windows.
    out["misaligned"] = np.roll(h, len(h) // 2) @ measure[:, 0]
    control = np.column_stack([np.ones(len(h)), unit_rank(np.flatnonzero(use)),
                               np.nan_to_num(pred[:, 0])])
    out["partial"] = residual(h, control) @ residual(measure[:, 0], control)
    k = max(1, len(mae) // 5)
    order = np.argsort(h)
    out["hard_ms"], out["easy_ms"] = mae[order[-k:]].mean(), mae[order[:k]].mean()
    out["gap_ms"] = out["hard_ms"] - out["easy_ms"]
    out["h_minus_nps"] = out["H60_0"] - out["NPS"]
    out["h_minus_nps_sd"] = out["H60_0_sd"] - out["NPS_sd"]
    for name in list(scores)[1:]:
        out["h_minus_" + name] = out["H60_0"] - out[name]
    # Distinguish the mean of three correlations from the correlation of
    # the mean local score. Average within each play before bootstrapping.
    for arm in ARMS:
        if f"{arm}_mean" not in scores:
            continue
        for prefix, suffix in [("", ""), ("", "_sd"), ("equal_nps_", ""),
                               ("equal_nps_", "_sd"), ("", "_penalty")]:
            if prefix and not len(a):
                continue
            for_avg = [out[f"{prefix}{arm}_{i}{suffix}"] for i in range(3)]
            out[f"{prefix}{arm}_single{suffix}"] = np.mean(for_avg)
            if arm == "H60":
                out[f"{prefix}ensemble_gain{suffix}"] = (
                    out[f"{prefix}H60_mean{suffix}"] - np.mean(for_avg))
            elif f"{prefix}H60_single{suffix}" in out:
                out[f"{prefix}contrast_{arm}{suffix}"] = (
                    out[f"{prefix}H60_single{suffix}"] - np.mean(for_avg))
    if "H60_single" in out:
        for suffix in ("", "_sd"):
            out[f"contrast_NPS{suffix}"] = out[f"H60_single{suffix}"] - out[f"NPS{suffix}"]
    return out


def summary(rows):
    # Repeated plays of one chart share the chart's unit weight. Cluster
    # different difficulties of the same set when resampling charts.
    df = pd.DataFrame(rows)
    data = df.groupby(["set_id", "chart"], sort=True).mean(numeric_only=True)
    groups = pd.factorize(data.index.get_level_values(0))[0]
    n = groups.max() + 1
    draw = np.random.default_rng(20261218).integers(0, n, (3000, n))
    result = dict(plays=len(df), charts=len(data), families=int(n),
                  windows=int(df.windows.sum()), onsets=int(df.onsets.sum()),
                  median_match=float(df.match.median()), pairs=int(df.pairs.sum()),
                  paired_plays=int((df.pairs > 0).sum()), paired_charts=int((data.pairs > 0).sum()))
    for name in data.columns.drop(["windows", "onsets", "match", "pairs"]):
        x = data[name].to_numpy()
        valid = np.isfinite(x)
        if not valid.any():
            continue
        cnt = np.bincount(groups, weights=valid, minlength=n)[draw].sum(axis=1)
        sums = np.bincount(groups, weights=np.nan_to_num(x), minlength=n)[draw].sum(axis=1)
        ci = np.quantile(sums[cnt > 0] / cnt[cnt > 0], [.025, .975])
        result[name] = [round(float(v), 6) for v in (x[valid].mean(), *ci)]
    return result


def main(gate, seconds, names, viewer=False):
    charts = p4.chart_table()
    if names[0] != "H60_0":
        raise ValueError("First model must be H60_0")
    values = {}
    for name in names:
        with np.load(OUT / f"{name}.npz", allow_pickle=False) as f:
            values[name] = dict(f)
    rows = []
    traces = []
    with np.load(OUT / f"timing_{gate}.npz", allow_pickle=False) as data:
        for key in data.files:
            row = charts.loc[int(key)]
            ev = raster._events(p4.history.OSU_DIR / f"{key}.osu", row.checksum, row.notes)
            scores = {name: val[key] for name, val in values.items()}
            for arm in ARMS:
                members = [f"{arm}_{i}" for i in range(3)]
                if set(members) <= set(names):
                    scores[arm + "_mean"] = np.mean([scores[k] for k in members], axis=0)
            records = [] if viewer else None
            for e in data[key]:
                x = compare(ev, e, scores, seconds, gate, records)
                if x is not None:
                    rows.append(dict(chart=int(key), set_id=row.beatmapset_id, split=row.split, **x))
            if records:
                text = (p4.history.OSU_DIR / f"{key}.osu").read_text(encoding="utf-8-sig", errors="replace")
                meta = {k: v.strip() for k, _, v in (s.partition(":") for s in text.splitlines())
                        if k in ("Title", "Version")}
                label = f"{meta.get('Title', key)} [{meta.get('Version', '')}] · {key}"
                traces.append(dict(label=label, split=row.split, records=records))
    out = {}
    for key, parts in [("all", p4.PARTS), ("train", ("train",)), ("outside_train", ("val", "test"))]:
        out[key] = summary([r for r in rows if r["split"] in parts])
        print(key, json.dumps({k: v for k, v in out[key].items()
                               if k.endswith("_single") or k in (
                                   "plays", "NPS", "H60_0", "H60_mean", "ensemble_gain", "gap_ms")}))
    suffix = "" if tuple(names) == MODELS else "_partial"
    (OUT / f"summary_{gate}_{seconds}{suffix}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    if viewer:
        template = Path(__file__).with_name("cnn_sv35_replay_view.html").read_text()
        payload = json.dumps(dict(seconds=seconds, charts=sorted(traces, key=lambda x: x["label"].lower())),
                             allow_nan=False, ensure_ascii=True).replace("<", "\\u003c")
        (OUT / f"viewer_{gate}_{seconds}{suffix}.html").write_text(template.replace("/*DATA*/null", payload))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=int, default=110)
    parser.add_argument("--seconds", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    if min(args.seconds, args.gate) <= 0:
        parser.error("Expected positive window and matching gate")
    main(args.gate, args.seconds, args.models, args.viewer)
