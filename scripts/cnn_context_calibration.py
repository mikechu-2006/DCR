"""Post hoc P4 validation diagnostics for archived A and G scores.

Run from the repository root with python -B scripts/cnn_context_calibration.py.
Only beta is refitted. Accounts may occur in multiple mapset folds. The
pair-specific scales diagnose confidence and do not define single-chart scores.
"""
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_context_summary as s  # noqa: E402

ROOT = s.data.RUN_DIR / "context"
FEATURES = ROOT.parent / "val_features.csv"
GROUPS = ("both_long_mixed_density", "both_long_high")
FOLD_SEEDS = (20261214, 42)


def blocks(val, families, seed):
    """Hold out both endpoint folds from the calibration set, including diagonal blocks."""
    ids, inverse = np.unique(families, return_inverse=True)
    folds = (np.random.default_rng(seed).permutation(len(ids)) % 5)[inverse]
    left, right = folds[val.ia], folds[val.ib]
    seen = np.zeros(len(left), dtype=int)
    for i, j in combinations_with_replacement(range(5), 2):
        held = (np.minimum(left, right) == i) & (np.maximum(left, right) == j)
        fit = (left != i) & (left != j) & (right != i) & (right != j)
        seen += held
        yield fit, held
    if not np.all(seen == 1):
        raise ValueError("Incomplete or repeated validation pairs")


def scales(z, y, w, mask):
    """Minimize record NLL separately for each model seed on the selected pairs."""
    if not mask.any():
        raise ValueError("No calibration pairs")
    target, weight = y[mask], w[mask]

    def fit(x):
        def derivative(beta):
            return np.sum(weight * x * (expit(beta * x) - target))

        return brentq(derivative, 1e-6, 1e3)

    return np.array([fit(x) for x in z[:, mask]])[:, None]


def nll(y, logits):
    return np.logaddexp(0, logits) - y * logits


def cross_fit(val, families, groups, z, seed):
    """Use raw differences. No full-validation beta enters a held-out prediction."""
    y, w = val.y, val.weight
    global_loss, specific_loss = np.full_like(z, np.nan), np.full_like(z, np.nan)
    scale_ratio = np.full_like(z, np.nan)
    for fit, held in blocks(val, families, seed):
        global_beta = scales(z, y, w, fit)
        global_loss[:, held] = nll(y[held], global_beta * z[:, held])
        for mask in groups.values():
            target = held & mask
            group_beta = scales(z, y, w, fit & mask)
            specific_loss[:, target] = nll(y[target], group_beta * z[:, target])
            scale_ratio[:, target] = group_beta / global_beta
    results = {}
    for name, mask in groups.items():
        baseline, separate = [np.average(x[:, mask], weights=w[mask], axis=1)
                              for x in (global_loss, specific_loss)]
        delta = separate - baseline
        ratios = np.average(scale_ratio[:, mask], weights=w[mask], axis=1)
        results[name] = dict(global_nll=float(baseline.mean()), group_nll=float(separate.mean()),
                             delta=float(delta.mean()), delta_by_seed=delta.tolist(),
                             mean_beta_ratio_by_seed=ratios.tolist(),
                             contribution=float(delta.mean() * w[mask].sum() / w.sum()))
    return results


def inputs(val, summary, arm, lengths):
    frames = []
    for seed in s.SEEDS:
        path = ROOT / str(seed) / arm / "val_scores.csv"
        if s.digest(path) != summary["runs"][str(seed)]["scores"][arm]:
            raise ValueError(f"Unrecognized validation scores in {path}")
        df = pd.read_csv(path).set_index("beatmap_id", verify_integrity=True)
        if sorted(df.index) != val.ids or not np.array_equal(df.loc[val.ids].n_frames, lengths):
            raise ValueError(f"Chart mismatch in {path}")
        frames.append(df.loc[val.ids])
    return {name: np.stack([f[name].to_numpy() for f in frames]) for name in s.READOUTS}


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    if (summary["split"] != "val" or summary["seeds"] != list(s.SEEDS)
            or summary["common"]["split_sha256"] != s.digest(s.data.SPLIT)
            or summary["common"]["val_features_sha256"] != s.digest(FEATURES)):
        raise ValueError("Mismatched P4 inputs")
    val = s.validation_set(s.development_rows())
    lengths = pd.read_csv(FEATURES).n_frames.to_numpy()
    nps, families = s.validation_features(val, lengths, FEATURES)
    masks = s.group_masks(val, lengths, nps)
    groups = {k: masks[k] for k in GROUPS}
    w = val.weight
    report = dict(
        split="val", seeds=list(s.SEEDS), coverage=val.coverage, mapsets=len(np.unique(families)),
        source_sha256=s.digest(ROOT / "summary.json"),
        groups={k: dict(pairs=int(m.sum()), share=float(w[m].sum()/w.sum())) for k, m in groups.items()},
        notes=["Post hoc diagnostic only. Mapset folds can share accounts. Original record weights retained.",
               "Each calibration fit excludes every pair touching either held-out mapset fold.",
               "Cross-fit delta is group minus global NLL. Contribution weights this delta by group share.",
               "Group beta depends on both charts. It is unsuitable for single-chart scoring.",
               "Pooling uses separate full-validation scales, held fixed when dropping each mapset."],
        arms={})
    for arm in "AG":
        row = report["arms"][arm] = {}
        losses = {}
        for name, scores in inputs(val, summary, arm, lengths).items():
            z = scores[:, val.ib] - scores[:, val.ia]
            ref = summary["readouts"][name]["by_seed"][arm]
            beta = np.array([x["beta"] for x in ref])[:, None]
            losses[name] = nll(val.y, beta * z)
            by_seed = np.average(losses[name], weights=w, axis=1)
            np.testing.assert_allclose(by_seed, [x["nll"] for x in ref], atol=1e-10, rtol=0)
            row[name] = dict(full_validation_nll=float(by_seed.mean()),
                             cross_fit={k: cross_fit(val, families, groups, z, k) for k in FOLD_SEEDS})
        diff = losses["score_p02"] - losses["score"]
        deltas = np.average(diff, weights=w, axis=1)
        row["pooling_02_minus_01"] = dict(
            mean=float(deltas.mean()), by_seed=deltas.tolist(),
            leave_one_mapset_out=s.family_sensitivity(val, diff.mean(0), families))
        print(arm, "pooling delta", deltas.mean(), "fold deltas",
              [item[GROUPS[0]]["delta"] for item in row["score"]["cross_fit"].values()])
    s.dump(ROOT / "calibration.json", report)


if __name__ == "__main__":
    main()
