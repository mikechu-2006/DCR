#!/usr/bin/env python
"""run_legacy_sweep -- rerun the legacy multiseed rank experiments through the
unified rank-metric engine (scripts/rank_metric_suite.py).

The engine is invoked exactly as mandated for this sweep::

    python scripts/rank_metric_suite.py \
        --split-table <split parquet> --calib-split train --test-split test \
        --scores <per-chart score parquet> --out <metrics.json> \
        --out-csv <metrics.csv> --calib-pairs 5000000

so beta is fitted on the TRAIN split under each convention and frozen for the
TEST split.  Per-chart score tables are assembled from the existing legacy
signals with scripts/make_legacy_scores.py (7 legacy scores + msd_overall).

Run status goes to results/unified/legacy/run_status.csv; per-seed engine
outputs go to results/unified/legacy/runs/<protocol>/s<seed>/.

Usage
-----
python results/unified/legacy/run_legacy_sweep.py --groups core,optional
python results/unified/legacy/run_legacy_sweep.py --groups core,optional,extra
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/unified/legacy"
SCORES = OUT / "scores"
RUNS = OUT / "runs"
VALIDATE = OUT / "validate"
ENGINE = ROOT / "scripts/rank_metric_suite.py"
BUILDER = ROOT / "scripts/make_legacy_scores.py"

MSD_1K = "data/processed/rank_signals_1k.parquet"
MSD_RM = "data/processed/rank_signals_randommerge_od.parquet"
SEEDS = (1, 2, 3, 4, 5)


def build_specs(groups: set[str]) -> list[dict]:
    specs: list[dict] = []

    def add(protocol, family, arm, split, signals, msd, group):
        specs.append(dict(protocol=protocol, family=family, arm=arm,
                          split=split, signals=signals, msd=msd, group=group))

    # ---- core: the experiments the task names explicitly -------------------
    for p in ("p2", "p4"):
        add(f"1k-{p}", "1k", p,
            f"data/processed/step1_1k_pairbest_{p}_s{{seed}}.parquet",
            f"results/p4_multiseed/{p}/s{{seed}}/signals.parquet", MSD_1K, "core")
    for p in ("p2", "p4"):
        add(f"randommerge-{p}", "randommerge", p,
            f"data/processed/step1_randommerge_{p}_s{{seed}}.parquet",
            f"results/randommerge_p2p4_hpc/{p}/s{{seed}}/signals_all.parquet",
            MSD_RM, "core")

    # ---- optional cheap variants (1k-sized) --------------------------------
    if "optional" in groups or "all" in groups:
        for p in ("p2", "p4"):
            add(f"1k-canon-{p}", "p4_multiseed_canon", p,
                f"data/processed/step1_1k_pairbest_{p}_s{{seed}}.parquet",
                f"results/p4_multiseed_canon/{p}/s{{seed}}/signals.parquet",
                MSD_1K, "optional")
        for arm in ("audio", "legacy"):
            for p in ("p2", "p4"):
                add(f"1k-audio-{arm}-{p}", "p4_multiseed_audio", f"{arm}/{p}",
                    f"data/processed/step1_1k_pairbest_{p}_s{{seed}}.parquet",
                    f"results/p4_multiseed_audio/{arm}/{p}/s{{seed}}/signals.parquet",
                    MSD_1K, "optional")
        for arm in ("legacy", "canon", "published"):
            for p in ("p2", "p4"):
                add(f"pub-{p}-{arm}", "p2p4_pub", f"{arm}/{p}",
                    f"data/processed/step1_1k_pairbest_{p}pub_s{{seed}}.parquet",
                    f"results/p2p4_pub/{arm}/{p}/s{{seed}}/signals.parquet",
                    MSD_1K, "optional")

    # ---- extra: randommerge OD-legacy arms (only if asked) ----------------
    if "extra" in groups or "all" in groups:
        for p in ("p2", "p4"):
            add(f"randommerge-od-{p}", "randommerge_od_legacy", p,
                f"data/processed/step1_randommerge_{p}_s{{seed}}.parquet",
                f"results/randommerge_od_legacy/{p}/s{{seed}}/signals_pool.parquet",
                MSD_RM, "extra")
    return specs


def run(cmd: list[str], log_path: Path) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("w") as fh:
        fh.write("$ " + " ".join(cmd) + "\n\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh,
                              stderr=subprocess.STDOUT, text=True)
    elapsed = time.perf_counter() - t0
    tail = log_path.read_text().splitlines()[-6:]
    return proc.returncode, "\n".join(tail) + f"\n[elapsed {elapsed:.1f}s]"


def prepare_scores(spec: dict, seed: int, force: bool) -> tuple[Path, str | None]:
    """Build the engine score table; returns (path, error-or-None)."""
    split = ROOT / spec["split"].format(seed=seed)
    signals = ROOT / spec["signals"].format(seed=seed)
    if not split.exists():
        return Path(), f"missing split table {split.relative_to(ROOT)}"
    if not signals.exists():
        return Path(), f"missing signals table {signals.relative_to(ROOT)}"
    out = SCORES / f"{spec['protocol']}-s{seed}.parquet"
    if out.exists() and not force:
        return out, None
    cmd = [sys.executable, str(BUILDER), "--signals", str(signals),
           "--out", str(out)]
    if spec["msd"]:
        msd = ROOT / spec["msd"]
        if not msd.exists():
            return Path(), f"missing msd source {spec['msd']}"
        cmd += ["--msd-source", str(msd)]
    log = RUNS / spec["protocol"] / f"s{seed}" / "build_scores.log"
    code, tail = run(cmd, log)
    if code != 0:
        return Path(), f"score build failed: {tail}"
    return out, None


def run_engine(spec: dict, seed: int, scores: Path, calib: str,
               out_dir: Path, force: bool, tag: str = "") -> dict:
    split = ROOT / spec["split"].format(seed=seed)
    out_json = out_dir / f"metrics{tag}.json"
    out_csv = out_dir / f"metrics{tag}.csv"
    if out_json.exists() and out_csv.exists() and not force:
        return dict(status="cached", seconds=0.0, message="")
    cmd = [sys.executable, str(ENGINE),
           "--split-table", str(split),
           "--calib-split", calib,
           "--test-split", "test",
           "--scores", str(scores),
           "--out", str(out_json),
           "--out-csv", str(out_csv),
           "--calib-pairs", "5000000"]
    log = out_dir / f"run{tag}.log"
    t0 = time.perf_counter()
    code, tail = run(cmd, log)
    elapsed = time.perf_counter() - t0
    if code != 0:
        return dict(status="failed", seconds=elapsed, message=tail)
    return dict(status="ok", seconds=elapsed, message="")


def do_sweep(groups: set[str], force: bool) -> None:
    specs = build_specs(groups)
    rows = []
    total = len(specs) * len(SEEDS)
    done = 0
    for spec in specs:
        for seed in SEEDS:
            done += 1
            print(f"[{done}/{total}] {spec['protocol']} s{seed}", flush=True)
            scores, err = prepare_scores(spec, seed, force)
            out_dir = RUNS / spec["protocol"] / f"s{seed}"
            if err:
                print(f"  SKIP: {err}", flush=True)
                rows.append(dict(protocol=spec["protocol"], family=spec["family"],
                                 arm=spec["arm"], group=spec["group"], seed=seed,
                                 status="missing", seconds=0.0, message=err,
                                 scores="", split=spec["split"].format(seed=seed)))
                continue
            res = run_engine(spec, seed, scores, "train", out_dir, force)
            print(f"  {res['status']} ({res['seconds']:.1f}s)", flush=True)
            if res["message"]:
                print(res["message"], flush=True)
            rows.append(dict(protocol=spec["protocol"], family=spec["family"],
                             arm=spec["arm"], group=spec["group"], seed=seed,
                             status=res["status"], seconds=round(res["seconds"], 1),
                             message=res["message"].replace("\n", " | ")[:500],
                             scores=str(scores.relative_to(ROOT)),
                             split=spec["split"].format(seed=seed)))
            pd.DataFrame(rows).to_csv(OUT / "run_status.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "run_status.csv", index=False)
    print(f"[sweep] wrote {OUT / 'run_status.csv'}", flush=True)


def do_validation(force: bool) -> None:
    """In-sample beta diagnostic for 1k p2/p4 seed 1 (calib split = test)."""
    specs = {s["protocol"]: s for s in build_specs({"core"})}
    VALIDATE.mkdir(parents=True, exist_ok=True)
    rows = []
    for protocol in ("1k-p2", "1k-p4"):
        spec = specs[protocol]
        seed = 1
        scores, err = prepare_scores(spec, seed, force)
        if err:
            print(f"[validation] {protocol}: {err}", flush=True)
            continue
        out_dir = VALIDATE
        res = run_engine(spec, seed, scores, "test", out_dir, force,
                         tag=f"-{protocol}-s1-insample")
        print(f"[validation] {protocol}: {res['status']} "
              f"({res['seconds']:.1f}s)", flush=True)
        rows.append(dict(protocol=protocol, seed=seed, status=res["status"],
                         seconds=round(res["seconds"], 1),
                         message=res["message"].replace("\n", " | ")[:300]))
    if rows:
        pd.DataFrame(rows).to_csv(VALIDATE / "validation_status.csv", index=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", default="core,optional",
                    help="comma list of core,optional,extra (or 'all')")
    ap.add_argument("--force", action="store_true",
                    help="redo cached score tables / engine runs")
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args(argv)
    groups = {g.strip() for g in args.groups.split(",") if g.strip()}
    for d in (SCORES, RUNS, VALIDATE):
        d.mkdir(parents=True, exist_ok=True)
    if not args.skip_sweep:
        do_sweep(groups, args.force)
    if not args.skip_validation:
        do_validation(args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
