"""Check two fixed pool choices on the available seed-0/1/2 CPU validation CSVs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import ROOT, SEEDS, EvalSet  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402

FOCUS = (4962170, 320645)
POOLS = ("original", "p1_0.01", "p2_0.2")


def check(path, val, masks):
    df = pd.read_csv(path, usecols=["beatmap_id", *POOLS]).set_index("beatmap_id", verify_integrity=True)
    keep = masks["without_fixed"]
    scores, losses = {}, {}
    for name in POOLS:
        d = val.vector(df[name].to_dict())
        full = fit_beta(d, val.ia, val.ib, val.y, val.weight)
        refit = fit_beta(d, val.ia[keep], val.ib[keep], val.y[keep], val.weight[keep])
        loss = val.losses(d, full)
        losses[name] = loss
        nll = {label: float(np.average(loss[m], weights=val.weight[m])) for label, m in masks.items()}
        nll["without_refit"] = float(np.average(val.losses(d, refit)[keep], weights=val.weight[keep]))
        if nll["without_refit"] > nll["without_fixed"] + 1e-10:
            raise ValueError(f"Calibration did not minimize NLL for {path} {name}")
        scores[name] = dict(beta=float(full), beta_refit=float(refit), nll=nll,
                            rank={str(i): float(df[name].rank().at[i]) for i in FOCUS})
    for name in POOLS[1:]:
        weighted = val.weight * (losses["original"] - losses[name])
        total = weighted.sum()
        chart = sum(np.bincount(idx, weights=weighted, minlength=len(val.ids)) for idx in (val.ia, val.ib))
        gain = {k: scores["original"]["nll"][k] - v for k, v in scores[name]["nll"].items()}
        if abs(total / val.weight.sum() - gain["all"]) > 1e-12:
            raise ArithmeticError("Mismatch between weighted gain and NLL change")
        scores[name].update(gain=gain, focus_contribution=float(weighted[~keep].sum() / val.weight.sum()),
                            focus_share=float(weighted[~keep].sum() / total) if abs(total) > 1e-12 else None,
                            top5=[val.ids[j] for j in np.argsort(-chart, kind="stable")[:5]])
    return scores


def analyze(root, seeds):
    rows = pd.read_csv(ROOT / "results/report/evaluation_records.csv.gz", nrows=39367)
    if not rows.split.eq("val").all():
        raise ValueError("Expected the validation block first")
    ids = pd.read_csv(ROOT / "manifests/report_charts.csv.gz", usecols=["beatmap_id"])
    val = EvalSet(rows[rows.beatmap_id.isin(ids.beatmap_id)], "val")
    masks = {str(i): (val.ia == val.pos[i]) | (val.ib == val.pos[i]) for i in FOCUS}
    focus = np.logical_or.reduce(list(masks.values()))
    masks.update(all=np.ones(len(val.y), dtype=bool), focus=focus, without_fixed=~focus)
    if (len(val.ids), len(val.rows), len(val.y), int(focus.sum())) != (1450, 39351, 96098, 2136):
        raise ValueError("Validation coverage changed")
    counts = {k: dict(pairs=int(m.sum()), weight=float(val.weight[m].sum())) for k, m in masks.items()}
    result = dict(split="val", coverage=counts, missing=[], arms={})
    for arm in "AE":
        runs = {}
        for seed in seeds:
            path = root / "explore/pool_cpu" / str(seed) / "joint" / f"{arm}.csv"
            if path.is_file():
                runs[seed] = check(path, val, masks)
            else:
                result["missing"].append(f"{arm}/{seed}")
        if not runs:
            continue
        summary = {}
        for name in POOLS[1:]:
            gains = pd.DataFrame([scores[name]["gain"] for scores in runs.values()])
            summary[name] = dict(mean_gain=gains.mean().to_dict(), positive_seeds=(gains > 0).sum().to_dict(),
                                 top5_count={str(i): sum(i in r[name]["top5"] for r in runs.values())
                                             for i in FOCUS})
        result["arms"][arm] = dict(seeds=runs, summary=summary)
    if not result["arms"]:
        raise FileNotFoundError("No A/E CPU validation pool scores found")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/cnn_history")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    print(json.dumps(analyze(args.run_dir, args.seeds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
