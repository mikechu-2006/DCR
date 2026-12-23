"""Account-held-out validation of pooling on fixed seed-0 CNN scores."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import ROOT, EvalSet, _read_scores  # noqa: E402
from scripts.cnn_history_groups import chart_features, references, validation_rows  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402

FOLD_SEED = 20261213
REFS = {"T16": "dcr_16_s0", "T60": "dcr_60_endpoint_s0"}
ARMS = "AE"
BINS = ("both_low", "mixed", "both_high")


def load_pools(val, path):
    table = pd.read_csv(path).set_index("beatmap_id", verify_integrity=True)
    if sorted(table.index) != val.ids or not np.isfinite(table.to_numpy()).all():
        raise ValueError(f"Unexpected scores in {path}")
    if (table["p2_0.1"] - table.original).abs().max() > 1e-5:
        raise ValueError(f"Original pooling mismatch in {path}")
    return {k: table.loc[val.ids, k].to_numpy() for k in table if k != "p2_0.1"}


def split_accounts(val):
    n = val.coverage["comparable_accounts"]
    assignment = np.random.default_rng(FOLD_SEED).permutation(n) % 5
    return assignment[val.account]


def best_names(pools, train):
    return {arm: min((k for k in table if k != "original"),
                     key=lambda k: (train[f"{arm}/{k}"], k)) for arm, table in pools.items()}


def rank_charts(val, values):
    incident = sum(np.bincount(idx, weights=values, minlength=len(val.ids)) for idx in (val.ia, val.ib))
    return np.argsort(-incident, kind="stable")[:5]


def retained(val, top):
    return ~np.isin(val.ia, top) & ~np.isin(val.ib, top)


def crossfit(val, refs, pools, fold):
    """Select pools and calibrate all scores inside each complement of held-out accounts."""
    report, losses = [], {}
    loo = {a: {k: np.full(len(fold), np.nan) for k in ("original", "selected", *refs)}
           for a in pools}
    for i in range(5):
        held = fold == i
        fit = ~held
        params, train, full = {}, {}, {}

        def add(name, scores):
            beta = fit_beta(scores, val.ia[fit], val.ib[fit], val.y[fit], val.weight[fit])
            params[name] = float(beta)
            loss = val.losses(scores, beta)
            full[name] = loss
            train[name] = float(np.average(loss[fit], weights=val.weight[fit]))
            losses.setdefault(name, np.full(len(fold), np.nan))[held] = loss[held]

        for name, scores in refs.items():
            add(name, scores)
        for arm, table in pools.items():
            for name, scores in table.items():
                add(f"{arm}/{name}", scores)
        selected = best_names(pools, train)
        stress = {}
        for arm, best in selected.items():
            values = losses.setdefault(f"{arm}/selected", np.full(len(fold), np.nan))
            values[held] = losses[f"{arm}/{best}"][held]
            # Estimate the influential charts using only calibration accounts, then
            # remove the same five from both sides and redo selection and calibration.
            gain = full[f"{arm}/original"] - full[f"{arm}/{best}"]
            top = rank_charts(val, np.where(fit, val.weight * gain, 0.0))
            keep = retained(val, top)
            fit2, held2 = keep & fit, keep & held
            candidate_losses, calibration = {}, {}
            for key, scores in {**pools[arm], **refs}.items():
                beta = fit_beta(scores, val.ia[fit2], val.ib[fit2], val.y[fit2], val.weight[fit2])
                candidate_losses[key] = val.losses(scores, beta)
                calibration[f"{arm}/{key}"] = np.average(candidate_losses[key][fit2],
                                                        weights=val.weight[fit2])
            choice = best_names({arm: pools[arm]}, calibration)[arm]
            stress[arm] = dict(removed=[val.ids[k] for k in top], selected=choice)
            for name, stored in loo[arm].items():
                stored[held2] = candidate_losses[choice if name == "selected" else name][held2]
        held_nll = {k: float(np.average(v[held], weights=val.weight[held])) for k, v in losses.items()}
        report.append(dict(fold=i, accounts=len(np.unique(val.account[held])), pairs=int(held.sum()),
                           weight=float(val.weight[held].sum()), selected=selected, fit_beta=params,
                           fit_nll=train, held_nll=held_nll, exclude_by_fit_gain=stress))
    if not all(np.isfinite(v).all() for v in losses.values()):
        raise ValueError("Incomplete account predictions")
    return report, losses, loo


def summarize(val, losses, mask, arm):
    w = val.weight[mask]
    share = float(w.sum() / val.weight.sum())
    subset = {k.removeprefix(arm + "/"): v for k, v in losses.items()
              if k in REFS or k.startswith(arm + "/")}
    nll = {k: float(np.average(v[mask], weights=w)) for k, v in subset.items()}
    gain = {k: nll["original"] - v for k, v in nll.items() if k not in REFS}
    return dict(pairs=int(mask.sum()), weight=float(w.sum()), share=share, nll=nll, gain=gain,
                contribution={k: v * share for k, v in gain.items()},
                selected_gap={k: nll["selected"] - nll[k] for k in REFS})


def exclusions(val, losses, arm):
    """Highest total pair weight and largest positive weighted gain incident on each chart."""
    gain = losses[f"{arm}/original"] - losses[f"{arm}/selected"]
    result = {}
    for mode, values, n in (("weight", val.weight, 5), ("gain", val.weight * gain, 5),
                            ("gain1", val.weight * gain, 1), ("gain2", val.weight * gain, 2)):
        top = rank_charts(val, values)[:n]
        keep = retained(val, top)
        result[mode] = dict(removed=[val.ids[i] for i in top], **summarize(val, losses, keep, arm))
    return result


def partitions(val, run_dir, checksums):
    _, frames = _read_scores(run_dir / "0/joint/A/val_scores.csv", val)
    features = pd.DataFrame([chart_features(bid, checksums.at[bid], length)
                             for bid, length in zip(val.ids, frames)])
    out = {}
    for feature, values in features.items():
        cut = {"seconds": 120, "ln_fraction": 0.1}.get(feature, float(values.median()))
        high = (values.to_numpy() > cut).astype(int)
        out[feature] = (cut, high[val.ia] + high[val.ib])
    return out


def analyze(run_dir):
    checksums = pd.read_csv(ROOT / "manifests/report_charts.csv.gz").set_index("beatmap_id").checksum
    rows = validation_rows("evaluation_records.csv.gz", 39367)
    val = EvalSet(rows[rows.beatmap_id.isin(checksums.index)], "val")
    if (len(val.ids), len(val.rows), len(val.y)) != (1450, 39351, 96098):
        raise ValueError("Unexpected validation coverage")
    table, _ = references(val)
    refs = {k: table[name].to_numpy() for k, name in REFS.items()}
    pools = {arm: load_pools(val, run_dir / f"explore/pool_cpu/0/joint/{arm}.csv") for arm in ARMS}
    if set(pools["A"]) != set(pools["E"]) or len(pools["A"]) < 2:
        raise ValueError("Expected matching candidates in both arms")
    folds, losses, loo = crossfit(val, refs, pools, split_accounts(val))
    partitions_by_feature = partitions(val, run_dir, checksums)
    arms = {}
    for arm in ARMS:
        total = summarize(val, losses, np.ones(len(val.y), dtype=bool), arm)
        groups = {}
        for name, (cut, cat) in partitions_by_feature.items():
            bins = {label: summarize(val, losses, cat == j, arm) for j, label in enumerate(BINS)}
            for pool, change in total["gain"].items():
                if not np.isclose(sum(b["contribution"][pool] for b in bins.values()),
                                  change, atol=1e-12, rtol=0):
                    raise ValueError(f"Inconsistent {name} decomposition for {pool}")
            groups[name] = dict(cut=cut, bins=bins)
        exclude = exclusions(val, losses, arm)
        stress = {k if k in REFS else f"{arm}/{k}": v for k, v in loo[arm].items()}
        keep = np.isfinite(loo[arm]["original"])
        exclude["by_fit_gain_refit"] = summarize(val, stress, keep, arm)
        arms[arm] = dict(total=total, groups=groups, exclude=exclude)
    return dict(split="val", seed=0, refs=REFS, fold_seed=FOLD_SEED, coverage=val.coverage,
                folds=folds, arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/cnn_history")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = analyze(args.run_dir)
    path = args.out or args.run_dir / "explore/pool_groups_seed0.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)
    for arm, data in result["arms"].items():
        print(arm, data["total"]["nll"], [f["selected"][arm] for f in result["folds"]])


if __name__ == "__main__":
    main()
