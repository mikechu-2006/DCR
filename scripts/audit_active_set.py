#!/usr/bin/env python3
"""audit_active_set -- active-set stability and dead-segment audit.

Reads the compact .npz packs written by probe_near_threshold.py --save-audit:
  chart_ids, ptr, p, s, r, x, acts
and computes, for a target delta:
  * per-pack active mass / active count / collapse fraction
  * pairwise Jaccard of active sets across packs (seed/init/arm stability)
  * Jaccard across deltas within each pack
  * dead-segment and borderline-dead rates vs an init pack

Example:
  python scripts/audit_active_set.py     --packs near_sq_s0=.../audit_near_sq_test.npz,near_sq_s1=...     --init w0=.../audit_init_test.npz     --delta 0.035 --deltas 0.02,0.035,0.05,0.1     --out results/.../near_threshold/audit_s0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import probe_threshold_pool as ptp  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packs", required=True,
                    help="comma-separated name=path.npz entries")
    ap.add_argument("--init", required=True,
                    help="name=path.npz for the initial active set")
    ap.add_argument("--delta", type=float, default=0.035)
    ap.add_argument("--deltas", default="0.02,0.035,0.05,0.1")
    ap.add_argument("--dead-margin", type=float, default=0.1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-csv", default="")
    return ap.parse_args(argv)


def parse_named(s):
    out = {}
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit("expected name=path, got %r" % item)
        name, path = item.split("=", 1)
        out[name.strip()] = Path(path.strip())
    return out


def load_pack(path):
    z = np.load(path, allow_pickle=False)
    pack = {k: z[k] for k in z.files}
    for k in ("chart_ids", "ptr", "p", "s", "r", "x", "acts"):
        if k not in pack:
            raise SystemExit("%s: missing %s" % (path, k))
    return pack


def acts_at(pack, delta):
    x, acts = ptp.chart_scores(pack["r"].astype(np.float64),
                               pack["p"].astype(np.float64),
                               pack["ptr"], float(delta))
    return x, acts


def flat_acts(acts):
    return np.concatenate([a.astype(bool) for a in acts]) if acts else np.zeros(0, bool)


def per_chart_jaccard(a_flat, b_flat, ptr):
    out = np.zeros(len(ptr) - 1, np.float64)
    for c in range(len(ptr) - 1):
        a, b = int(ptr[c]), int(ptr[c + 1])
        aa = a_flat[a:b]
        bb = b_flat[a:b]
        inter = int(np.count_nonzero(aa & bb))
        union = int(np.count_nonzero(aa | bb))
        out[c] = 1.0 if union == 0 else inter / union
    return out


def summarize(v):
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()),
            "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)),
            "min": float(v.min()), "max": float(v.max())}


def active_stats(acts, p, ptr):
    frac = np.zeros(len(ptr) - 1, np.float64)
    n = np.zeros(len(ptr) - 1, np.int64)
    for c in range(len(ptr) - 1):
        a, b = int(ptr[c]), int(ptr[c + 1])
        pa = p[a:b].astype(np.float64)
        aa = acts[c].astype(bool)
        n[c] = int(aa.sum())
        frac[c] = float(pa[aa].sum() / max(1e-12, pa.sum()))
    return {"n_active": summarize(n), "active_mass_frac": summarize(frac),
            "collapse_frac": float((n <= 1).mean()) if len(n) else float("nan"),
            "empty_frac": float((n == 0).mean()) if len(n) else float("nan")}


def dead_stats(init_pack, pack, delta, margin):
    _, a0 = acts_at(init_pack, delta)
    xf, af = acts_at(pack, delta)
    a0f = flat_acts(a0)
    aff = flat_acts(af)
    id0 = np.repeat(np.asarray(init_pack["chart_ids"], np.int64),
                    np.diff(np.asarray(init_pack["ptr"], np.int64)))
    idf = np.repeat(np.asarray(pack["chart_ids"], np.int64),
                    np.diff(np.asarray(pack["ptr"], np.int64)))
    if len(id0) != len(idf) or not np.array_equal(id0, idf):
        raise SystemExit("init and arm packs are not token-aligned")
    dead = a0f & ~aff
    # x_f per token, r_f per token
    xf_tok = np.repeat(xf, np.diff(np.asarray(pack["ptr"], np.int64)))
    rf = pack["r"].astype(np.float64)
    borderline = dead & ((xf_tok - rf) < float(margin))
    n0 = int(a0f.sum())
    n_dead = int(dead.sum())
    n_border = int(borderline.sum())
    return {"n_init_active": n0, "n_dead": n_dead,
            "dead_rate": float(n_dead / max(1, n0)),
            "n_borderline_dead": n_border,
            "borderline_dead_rate": float(n_border / max(1, n0)),
            "dead_r_gap": summarize(xf_tok[dead] - rf[dead]) if n_dead else {"n": 0},
            "borderline_r_gap": summarize(xf_tok[borderline] - rf[borderline]) if n_border else {"n": 0}}


def main(argv=None) -> int:
    args = parse_args(argv)
    packs = {k: load_pack(v) for k, v in parse_named(args.packs).items()}
    init_name, init_path = next(iter(parse_named(args.init).items()))
    init_pack = load_pack(init_path)
    deltas = [float(x) for x in args.deltas.split(",") if x.strip()]

    ref_ids = init_pack["chart_ids"]
    ref_ptr = init_pack["ptr"]
    for name, pack in packs.items():
        if not np.array_equal(pack["chart_ids"], ref_ids) or not np.array_equal(pack["ptr"], ref_ptr):
            raise SystemExit("pack %s is not chart-aligned with init" % name)

    out = {"target_delta": float(args.delta), "init": init_name,
           "n_charts": int(len(ref_ptr) - 1), "packs": {},
           "pairwise_jaccard": {}, "delta_jaccard": {}, "dead": {},
           "active": {}}

    acts_target = {}
    for name, pack in packs.items():
        x, acts = acts_at(pack, args.delta)
        acts_target[name] = flat_acts(acts)
        out["active"][name] = active_stats(acts, pack["p"], pack["ptr"])
        out["dead"][name] = dead_stats(init_pack, pack, args.delta, args.dead_margin)
        # delta overlap within this pack
        delta_acts = {}
        for d in deltas:
            _, aa = acts_at(pack, d)
            delta_acts[d] = flat_acts(aa)
        out["delta_jaccard"][name] = {}
        for i, d1 in enumerate(deltas):
            for d2 in deltas[i + 1:]:
                j = per_chart_jaccard(delta_acts[d1], delta_acts[d2], pack["ptr"])
                out["delta_jaccard"][name]["%.4g|%.4g" % (d1, d2)] = summarize(j)

    names = list(packs)
    for i, a in enumerate(names):
        out["pairwise_jaccard"][a] = {}
        for b in names:
            if a == b:
                continue
            j = per_chart_jaccard(acts_target[a], acts_target[b], ref_ptr)
            out["pairwise_jaccard"][a][b] = summarize(j)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: out[k] for k in ("target_delta", "n_charts")}, indent=1), flush=True)
    for name in names:
        d = out["dead"][name]
        a = out["active"][name]
        print("[audit] %-16s dead=%.4f border=%.4f active_mass=%.4f n_act_med=%.1f" %
              (name, d["dead_rate"], d["borderline_dead_rate"],
               a["active_mass_frac"].get("median", float("nan")),
               a["n_active"].get("median", float("nan"))), flush=True)
    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pack", "dead_rate", "borderline_dead_rate",
                        "active_mass_median", "n_active_median", "collapse_frac"])
            for name in names:
                d = out["dead"][name]
                a = out["active"][name]
                w.writerow([name, d["dead_rate"], d["borderline_dead_rate"],
                            a["active_mass_frac"].get("median"),
                            a["n_active"].get("median"), a["collapse_frac"]])
    print("[audit] wrote %s" % args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
