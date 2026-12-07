#!/usr/bin/env python3
"""summarize_active_set_trace -- turn active_set_trace_*.json into the tables used
in docs/threshold_pooling_results.md.

Reports, for every stage:
  * overall active fraction, A-change vs the previous A, train loss, val/test NLL
  * the per-position-segment curve (p-weighted mean residual vs chart notemean)
  * each segment's share of the *active* judgement mass (direct influence) and
    its own active fraction

Usage:
  python scripts/summarize_active_set_trace.py results/.../active_set_trace_d100_l0.001.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(x, n=4):
    return "n/a" if x is None else ("%.*f" % (n, x))


def stage_line(st):
    return ("| %s | %s | %s | %s | %s | %s | %s | %s |"
            % (st["stage"], fmt(st["loss"], 5), fmt(st["active_frac"]),
               fmt(st.get("a_changed_p")), fmt(st["val"]["nll"], 6),
               fmt(st["test_nll"], 6), fmt(st["w_norm"]), st["n_active"]))


def segment_table(st, segs, key="segs_new"):
    rows = st.get(key) or []
    out = []
    for s in rows:
        out.append("| %d-%d | %s | %s | %s | %s | %d |"
                   % (s["tok"][0], s["tok"][1], fmt(s["mean_res"], 3),
                      fmt(s["active_share"]), fmt(s["active_frac"]),
                      fmt(s["p_share"]), s["n_active"]))
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", type=Path)
    ap.add_argument("--stages", default="", help="comma separated stage names (default all)")
    args = ap.parse_args(argv)
    d = json.loads(args.json.read_text())
    meta = d["meta"]
    print("## trace meta\n")
    print("- delta=%s lam=%s fit_pairs=%d max_outer=%s polish=%s elapsed=%.0f s"
          % (meta["delta"], meta["lam"], meta["fit_pairs"], meta["max_outer"],
             meta["polish_steps"], meta["elapsed_sec"]))

    want = [s.strip() for s in args.stages.split(",") if s.strip()]
    stages = [s for s in d["stages"] if not want or s["stage"] in want]

    print("\n## stage summary\n")
    print("| stage | train loss | active_frac | A_changed_p | val NLL | test NLL | \\|w\\| | n_active |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for st in stages:
        print(stage_line(st))

    for st in stages:
        print("\n## %s -- train segments (A after the fit)" % st["stage"])
        print("| tok | mean_res | active_share | active_frac | p_share | n_active |")
        print("|---|---:|---:|---:|---:|---:|")
        print(segment_table(st, d["segments"], "segs_new"))
        if st.get("segs_used"):
            print("\n## %s -- train segments (A used by the fit)" % st["stage"])
            print("| tok | mean_res | active_share | active_frac | p_share | n_active |")
            print("|---|---:|---:|---:|---:|---:|")
            print(segment_table(st, d["segments"], "segs_used"))
        print("\n## %s -- val segments" % st["stage"])
        print("| tok | mean_res | active_share | active_frac | p_share | n_active |")
        print("|---|---:|---:|---:|---:|---:|")
        print(segment_table(st["val"], d["segments"], "segs"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
