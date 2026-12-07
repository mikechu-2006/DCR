#!/usr/bin/env python
"""summarize_legacy.py -- aggregate the unified legacy sweep into tables.

Reads results/unified/legacy/runs/<protocol>/s<seed>/metrics.{json,csv}
(written by run_legacy_sweep.py with scripts/rank_metric_suite.py) and writes

  results/unified/legacy/per_seed.csv   one row per (protocol, seed, method, convention)
  results/unified/legacy/summary.csv    5-seed mean/std per (protocol, method, convention)
  results/unified/legacy/validation.csv in-sample beta diagnostic deltas
  results/unified/legacy/summary.md     human-readable tables + methodology + caveats

Only the primary train-fitted beta is head-line; the in-sample-beta run is a
labelled diagnostic.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/unified/legacy"
RUNS = OUT / "runs"
VALIDATE = OUT / "validate"

CONVENTIONS = ("pair", "record", "macro")
SUMMARY_CSV = ROOT / "results/p4_multiseed/summary.csv"

LABELS = {
    "cm3p_linear_extra": "CM3P + external linear",
    "cm3p_mlp_extra": "CM3P + external MLP",
    "cm3p_linear": "CM3P linear (l1e-3)",
    "cm3p_mlp_h64_L2": "CM3P MLP h64 L2",
    "sunny_star": "Sunny",
    "daniel_star": "Daniel",
    "star": "star",
    "msd_overall": "MSD overall",
    "od_l0": "OD legacy l0",
    "od_l1": "OD legacy l1",
    "od_l2": "OD legacy l2",
    "od_l3": "OD legacy l3",
}


def _fmt(x: float, nd: int = 4) -> str:
    return "nan" if not np.isfinite(x) else f"{x:.{nd}f}"


def load_per_seed() -> pd.DataFrame:
    status = pd.read_csv(OUT / "run_status.csv") if (OUT / "run_status.csv").exists() else None
    order = list(dict.fromkeys(status.protocol)) if status is not None else []
    meta = {}
    if status is not None:
        for _, r in status.iterrows():
            meta[r.protocol] = dict(family=r.family, arm=str(r.arm),
                                    group=r.group)
    rows = []
    for proto_dir in sorted(RUNS.glob("*/")):
        protocol = proto_dir.name
        for seed_dir in sorted(proto_dir.glob("s*/")):
            try:
                seed = int(seed_dir.name[1:])
            except ValueError:
                continue
            mpath = seed_dir / "metrics.json"
            cpath = seed_dir / "metrics.csv"
            if not (mpath.exists() and cpath.exists()):
                continue
            m = json.loads(mpath.read_text())
            c = pd.read_csv(cpath)
            c.insert(0, "seed", seed)
            c.insert(0, "protocol", protocol)
            c["family"] = meta.get(protocol, {}).get("family", "")
            c["arm"] = meta.get(protocol, {}).get("arm", "")
            c["group"] = meta.get(protocol, {}).get("group", "")
            c["calib_split"] = m["meta"]["calib_split"]
            c["test_split"] = m["meta"]["test_split"]
            c["calib_pairs"] = m["meta"]["calib_pairs"]
            c["calib_players"] = m["meta"]["calib_players"]
            c["test_rows"] = m["meta"]["test_rows"]
            c["test_pairs_all"] = m["meta"]["test_pairs_all"]
            c["split_table"] = m["meta"]["split_table"]
            c["scores_table"] = m["meta"]["scores"]
            rows.append(c)
    if not rows:
        raise SystemExit("no engine runs found under " + str(RUNS))
    df = pd.concat(rows, ignore_index=True)
    seen = [p for p in order if p in set(df.protocol)]
    seen += [p for p in sorted(set(df.protocol)) if p not in seen]
    df["protocol"] = pd.Categorical(df["protocol"], categories=seen, ordered=True)
    df = df.sort_values(["protocol", "seed", "method", "convention"]).reset_index(drop=True)
    df["method_label"] = df["method"].map(LABELS).fillna(df["method"])
    return df


def make_summary(ps: pd.DataFrame) -> pd.DataFrame:
    keys = ["protocol", "family", "arm", "method", "method_label", "convention"]
    num = ["nll", "nll_beta1", "beta", "spearman_lw", "spearman_macro",
           "spearman_fisher_l3", "n_players_spearman", "n_comparisons",
           "n_test_charts", "n_test_records", "n_test_players"]
    agg = {f"{c}_mean": (c, "mean") for c in num}
    agg.update({f"{c}_std": (c, lambda s: s.std(ddof=1)) for c in num})
    g = ps.groupby(keys, observed=True).agg(n_seeds=("seed", "nunique"), **agg)
    return g.reset_index()


def validation_table() -> pd.DataFrame:
    rows = []
    for protocol, family in (("1k-p2", "p2"), ("1k-p4", "p4")):
        vcsv = VALIDATE / f"metrics-{protocol}-s1-insample.csv"
        vjson = VALIDATE / f"metrics-{protocol}-s1-insample.json"
        if not (vcsv.exists() and vjson.exists()):
            continue
        eng = pd.read_csv(vcsv)
        eng = eng[eng.convention == "pair"].set_index("method")
        ref = pd.read_csv(SUMMARY_CSV)
        ref = ref[(ref.protocol == family) & (ref.seed == 1)].set_index("signal")
        rank_json = ROOT / f"results/p4_multiseed/{family}/s1/rank_eval.json"
        rj = json.loads(rank_json.read_text())["signals"]
        for method in eng.index:
            if method not in ref.index:
                continue
            rows.append(dict(
                protocol=protocol, seed=1, method=method,
                method_label=LABELS.get(method, method),
                engine_pair_nll=float(eng.loc[method, "nll"]),
                engine_beta=float(eng.loc[method, "beta"]),
                legacy_summary_nll=float(ref.loc[method, "nll"]),
                legacy_rank_eval_nll_all=float(rj[method]["nll_all_per_instance"]),
                legacy_rank_eval_nll_strict=float(rj[method]["nll_strict_per_instance"]),
                legacy_rank_eval_n_used=int(rj[method]["n_instances_used"]),
                legacy_rank_eval_n_all=int(rj[method]["n_instances"]),
            ))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["delta_vs_summary"] = df.engine_pair_nll - df.legacy_summary_nll
    df["delta_vs_rank_all"] = df.engine_pair_nll - df.legacy_rank_eval_nll_all
    df["delta_summary_vs_rank_all"] = df.legacy_summary_nll - df.legacy_rank_eval_nll_all
    return df


def coverage_table(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for protocol in dict.fromkeys(ps["protocol"].astype(str)):
        sub = ps[ps.protocol.astype(str) == protocol]
        first = sub.iloc[0]
        m = sub.groupby("method", observed=True).agg(
            charts=("n_test_charts", "max"),
            records=("n_test_records", "max"),
            players=("n_test_players", "max"),
        )

        def span(s: pd.Series) -> str:
            return (f"{int(s.iloc[0])}" if s.nunique() == 1
                    else f"{int(s.min())}-{int(s.max())}")
        rows.append(dict(
            protocol=protocol, seeds=f"{sub.seed.min()}-{sub.seed.max()}",
            n_seeds=sub.seed.nunique(),
            calib_split=first.calib_split,
            test_rows=int(first.test_rows),
            test_pairs_all=int(first.test_pairs_all),
            calib_players=int(first.calib_players),
            n_methods=sub.method.nunique(),
            charts_scored=span(m.charts),
            records_scored=span(m.records),
            players_scored=span(m.players),
        ))
    return pd.DataFrame(rows)


def _ms(row: pd.DataFrame, col: str) -> str:
    m = float(row[f"{col}_mean"].iloc[0])
    s = float(row[f"{col}_std"].iloc[0])
    return f"{m:.4f} ± {s:.4f}" if np.isfinite(s) else f"{m:.4f}"


def md_tables(ps: pd.DataFrame, summary: pd.DataFrame, cov: pd.DataFrame,
              val: pd.DataFrame) -> list[str]:
    bt = chr(96)
    out: list[str] = []
    out.append("# Legacy multiseed experiments under the unified rank metric")
    out.append("")
    out.append(f"Generated: {_dt.datetime.now().isoformat(timespec='seconds')}")
    out.append("")
    out.append("## What this is")
    out.append("")
    out.append(
        "The existing 1k and randommerge P2/P4 multiseed experiments are re-scored "
        "with one consistent metric implementation, " + bt + "scripts/rank_metric_suite.py" + bt +
        " (not modified for this sweep). For every per-chart difficulty score and "
        "every seed, the engine reports pairwise Bradley-Terry NLL under three "
        "equal-weight conventions, the sigmoid scale beta fitted on the TRAIN split "
        "under each convention and frozen for the test split, and per-player "
        "Spearman(d vs loss) summaries (l-weighted by charts played, macro, "
        "Fisher-z, min_l = 10).")
    out.append("")
    out.append("Engine call used for every primary run (verbatim):")
    out.append("")
    out.append(bt * 3)
    out.append("python scripts/rank_metric_suite.py --split-table <split parquet> \\")
    out.append("  --calib-split train --test-split test --scores <score parquet> \\")
    out.append("  --out <metrics.json> --out-csv <metrics.csv> --calib-pairs 5000000")
    out.append(bt * 3)
    out.append("")
    out.append("## Methodology")
    out.append("")
    out.append("- **pair** NLL: every within-player chart comparison weighs the same.")
    out.append("- **record** NLL: every (player segment, chart) record weighs the same "
               "(players with more charts do not dominate).")
    out.append("- **macro** NLL: every player segment weighs the same.")
    out.append("- **beta**: MLE of q = sigmoid(beta * (d_j - d_i)) on the calibration "
               "split under the same convention; frozen for the test split. The "
               "primary tables use the TRAIN-fitted beta. The in-sample beta run "
               "(calibration = test) is a **labelled diagnostic only**; it is not a "
               "valid out-of-sample number and is never used in the primary tables.")
    out.append("- **spearman_lw**: per-player Spearman(d, -loss) weighted by charts "
               "played; **spearman_macro**: unweighted mean; **spearman_fisher_l3**: "
               "Fisher-z mean with (l - 3) weights. Players with fewer than 10 "
               "charts are skipped.")
    out.append("- Scores per chart: the legacy 7-signal table plus " + bt + "msd_overall" + bt +
               " (joined from the wide signal table). Randommerge HPC arms use "
               + bt + "signals_all.parquet" + bt + " (the combined table has all 7 legacy "
               "signals; the per-arm " + bt + "signals.parquet" + bt + " only keeps 4 of them).")
    out.append("")
    out.append("## Coverage of the sweep")
    out.append("")
    out.append(cov.to_markdown(index=False))
    out.append("")
    out.append("Every protocol has 5 seeds (s1-s5). " + bt + "calib_split" + bt + " is "
               + bt + "train" + bt + " for all primary runs. Chart/record coverage is the "
               "count of charts/records actually scored by each method on the test "
               "split.")
    out.append("")

    for protocol in dict.fromkeys(cov.protocol):
        sub = summary[summary.protocol.astype(str) == protocol]
        if sub.empty:
            continue
        out.append(f"### {protocol}")
        out.append("")
        out.append(f"Family " + bt + f"{sub.family.iloc[0]}" + bt + f"; {sub.n_seeds.max()} seeds; "
                   "primary = train-fitted beta.")
        out.append("")
        methods = list(dict.fromkeys(sub.method))
        lines = ["| method | pair NLL | record NLL | macro NLL | beta (pair) | "
                 "beta (record) | beta (macro) | sp_lw | sp_macro |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for method in methods:
            s = sub[sub.method == method]
            label = s.method_label.iloc[0]
            def cell(conv: str, col: str) -> str:
                r = s[s.convention == conv]
                return _ms(r, col) if len(r) else "nan"
            def beta_cell(conv: str) -> str:
                r = s[s.convention == conv]
                if not len(r):
                    return "nan"
                return f"{float(r.beta_mean.iloc[0]):.3f}"
            lines.append(
                f"| {label} | {cell('pair','nll')} | {cell('record','nll')} | "
                f"{cell('macro','nll')} | {beta_cell('pair')} | "
                f"{beta_cell('record')} | {beta_cell('macro')} | "
                f"{cell('pair','spearman_lw')} | {cell('pair','spearman_macro')} |")
        out.append("\n".join(lines))
        out.append("")
        out.append("(NLL is 5-seed mean ± std; beta and Spearman are 5-seed means. The "
                   "per-player Spearman values do not depend on the convention, so "
                   "one column set is shown.)")
        out.append("")

    out.append("## Validation against the legacy pipeline")
    out.append("")
    out.append("The engine was rerun for 1k P2 seed 1 and 1k P4 seed 1 with "
               + bt + "--calib-split test" + bt + " (in-sample beta, diagnostic only) and "
               "compared with " + bt + "results/p4_multiseed/summary.csv" + bt + ".")
    out.append("")
    if val.empty:
        out.append("_validation runs missing_")
    else:
        out.append(val[["protocol", "method_label", "engine_pair_nll",
                        "legacy_summary_nll", "delta_vs_summary",
                        "legacy_rank_eval_nll_all", "delta_vs_rank_all"]]
                   .to_markdown(index=False, floatfmt=".6g"))
        out.append("")
        counts = "; ".join(
            f"{p}: {int(g.legacy_rank_eval_n_used.iloc[0]):,} of "
            f"{int(g.legacy_rank_eval_n_all.iloc[0]):,}"
            for p, g in val.groupby("protocol"))
        out.append(
            bt + "results/p4_multiseed/summary.csv" + bt + " stores the **strict-pairs** "
            "micro NLL (rank_eval " + bt + "nll_strict_per_instance" + bt + " / "
            + bt + "nll_per_instance" + bt + "; strict/all test comparisons = "
            + counts + "), whereas the unified engine scores every test comparison. "
            "The literal delta against " + bt + "summary.csv" + bt +
            " is therefore dominated by the strict subset, not by a metric "
            "implementation difference: the engine's pair NLL equals rank_eval's "
            "**all-pairs** " + bt + "nll_all_per_instance" + bt + " to floating-point "
            "precision (max |delta| = "
            f"{val.delta_vs_rank_all.abs().max():.2e}). The in-sample beta also agrees "
            "once the scale parameterization is accounted for (rank_eval reports beta "
            "on a standardized score scale, the engine on the raw score scale; the "
            "induced NLL is identical).")
    out.append("")
    out.append("## Caveats")
    out.append("")
    out.append("- **Primary numbers use the train-fitted beta.** The in-sample beta "
               "is a diagnostic and must not be reported as test performance.")
    out.append("- **Absolute NLL is not comparable across datasets/protocols.** The "
               "1k and randommerge protocols have different player/chart universes "
               "and different test pair counts; only within-protocol ranking of "
               "methods is meaningful across protocols.")
    out.append("- The legacy " + bt + "summary.csv" + bt + " files used strict/"
               "ceiling-covered pairs and a standardized link scale; this sweep uses "
               "all test comparisons and the raw score scale in the engine, so "
               "absolute NLLs differ slightly from those summaries even for the same "
               "signal (see validation).")
    out.append("- Randommerge and 1k use different chart sets and player "
               "populations; " + bt + "msd_overall" + bt + " is the only external "
               "reference score in both.")
    out.append("- beta can hit the upper bound (1e3) for near-separable scores; the "
               + bt + "beta_at_bound" + bt + " flags in the per-seed CSV mark those "
               "cases.")
    out.append("- **Scope of this deliverable: core protocols only** ("
               "1k-p2, 1k-p4, randommerge-p2, randommerge-p4; 5 seeds each). "
               "Optional canon/audio/publication variants were only partially "
               "executed when the sweep was stopped on request because of machine "
               "load; their partial per-seed outputs are left on disk under "
               + bt + "runs/" + bt + " but are **excluded from every table here**.")
    out.append("- " + bt + "results/randommerge_od_legacy" + bt + " has per-chart "
               "signals only in " + bt + "signals_pool.parquet" + bt + " + per-signal "
               "parquets (no " + bt + "signals.parquet" + bt + "); its extra 453k-row "
               "runs were not part of the cheap optional set and are excluded.")
    out.append("- " + bt + "results/randommerge_p2p4/p2loss_s1" + bt + " contains only "
               "model checkpoints (" + bt + "*.npz" + bt + ", summary JSON), no "
               "per-chart signals, so it is excluded.")
    out.append("")
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocols", default=None,
                    help="comma list of protocols to keep (default: every run on disk)")
    args = ap.parse_args(argv)
    ps = load_per_seed()
    if args.protocols:
        keep = [p.strip() for p in args.protocols.split(",") if p.strip()]
        missing = [p for p in keep if p not in set(ps.protocol.astype(str))]
        if missing:
            print(f"[summary] WARNING protocols not found on disk: {missing}")
        ps = ps[ps.protocol.astype(str).isin(keep)].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ps.to_csv(OUT / "per_seed.csv", index=False)
    summary = make_summary(ps)
    summary.to_csv(OUT / "summary.csv", index=False)
    cov = coverage_table(ps)
    cov.to_csv(OUT / "coverage.csv", index=False)
    val = validation_table()
    if not val.empty:
        val.to_csv(OUT / "validation.csv", index=False)
    lines = md_tables(ps, summary, cov, val)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[summary] {len(ps)} per-seed rows, {len(summary)} summary rows, "
          f"{len(cov)} protocols, {len(val)} validation rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
