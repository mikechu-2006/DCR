#!/usr/bin/env python
"""Summarize the attribute-line 5-seed set-P4 results and apply the ATTR rule.

Rule (pre-registered before H4c behaviour results were inspected):
  choose a19d as ATTR iff
    (a) its 5-seed mean NLL delta vs a20d is <= +0.005 for BOTH linear and
        linear_extra, and
    (b) its VSRG Dan MAE is within +0.01 of a20d, and
    (c) the channel-shuffle control does not show a20d's gain as an artefact
        (a20shuf mean NLL must be worse than a20d; reported, not a hard gate
        because the shuffle arm is a different training run).
  otherwise choose a20d.
Also reports the a19d VSRG number when the ablation summary is present.

Usage: python scripts/analyze_attr_decision.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["a0d", "a17d", "a19d", "a20d", "a20shuf"]
METHODS = ["CM3P 线性 (λ1e-3)", "CM3P + external 线性"]


def load(arm: str) -> pd.DataFrame | None:
    path = ROOT / "results/d2v_attr_d_cached" / arm / "setp4_5seed/summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def main() -> int:
    out = {"arms": {}, "missing": []}
    frames = {}
    for arm in ARMS:
        df = load(arm)
        if df is None:
            out["missing"].append(arm)
            continue
        frames[arm] = df
        rows = {}
        for method in METHODS:
            part = df[df.method == method]
            if part.empty:
                continue
            rows[method] = {
                "n_seeds": int(len(part)),
                "nll_mean": float(part.nll.mean()),
                "nll_std": float(part.nll.std(ddof=1)) if len(part) > 1 else None,
                "seeds": [float(x) for x in part.nll.tolist()],
                "ceiling_mean": float(part.ceiling_nll.mean()),
            }
        out["arms"][arm] = rows

    # per-seed paired deltas a19d - a20d (same seed, same split/ceiling)
    paired = {}
    if "a19d" in frames and "a20d" in frames:
        for method in METHODS:
            a = frames["a19d"]
            b = frames["a20d"]
            a = a[a.method == method].set_index("seed").nll
            b = b[b.method == method].set_index("seed").nll
            common = sorted(set(a.index) & set(b.index))
            d = [float(a[s] - b[s]) for s in common]
            paired[method] = {"seeds": common, "delta": d,
                              "mean": float(sum(d) / len(d)) if d else None,
                              "n_negative": int(sum(x < 0 for x in d))}
    out["paired_a19d_minus_a20d"] = paired

    # VSRG Dan row
    try:
        import re
        txt = (ROOT / "results/benchmark_attr/summary_ablation.md").read_text()
        dan = {}
        for arm in ("A0D", "A17D", "A19D", "A20D"):
            m = re.search(
                r"\|\s*" + arm + r"\s*\|[^|]*\|\s*([0-9.]+)", txt)
            if m:
                dan[arm] = float(m.group(1))
        out["vsrg_dan_mae"] = dan
    except Exception:  # noqa: BLE001
        pass

    dec = {"chosen": None, "reasons": []}
    if "a19d" in out["arms"] and "a20d" in out["arms"]:
        lin = paired.get("CM3P 线性 (λ1e-3)", {})
        ext = paired.get("CM3P + external 线性", {})
        ok_acc = (lin.get("mean") is not None and ext.get("mean") is not None
                  and lin["mean"] <= 0.005 and ext["mean"] <= 0.005)
        dan = out.get("vsrg_dan_mae", {})
        ok_dan = ("A19D" in dan and "A20D" in dan
                  and (dan["A19D"] - dan["A20D"]) <= 0.01)
        dec["reasons"].append(f"acc_linear_delta={lin.get('mean')}")
        dec["reasons"].append(f"acc_ext_delta={ext.get('mean')}")
        dec["reasons"].append(f"dan_a19d_minus_a20d={dan.get('A19D', None)} vs {dan.get('A20D', None)}")
        dec["chosen"] = "a19d" if (ok_acc and ok_dan) else "a20d"
    # shuffle negative control: aligned attrs should beat the shuffled arm
    if "a20d" in frames and "a20shuf" in frames:
        shuf = {}
        for method in METHODS:
            a = frames["a20d"][frames["a20d"].method == method].nll
            b = frames["a20shuf"][frames["a20shuf"].method == method].nll
            shuf[method] = {
                "a20d_mean": float(a.mean()),
                "a20shuf_mean": float(b.mean()),
                "aligned_minus_shuffled": float(a.mean() - b.mean()),
            }
        out["shuffle_control"] = shuf
        dec["reasons"].append("shuffle aligned_minus_shuffled=" + json.dumps(
            {k: round(v["aligned_minus_shuffled"], 5) for k, v in shuf.items()}))
    out["decision"] = dec
    path = ROOT / "results/d2v_e1_e3/attr_decision.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("\nwrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
