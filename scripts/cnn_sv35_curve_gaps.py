"""Train-only audit of sampling by observed and predicted gaps on frozen L."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_p4 as p4  # noqa: E402

RUN = p4.RUN_DIR / "old90"
DIRS = [ROOT / "runs/cnn_p4_sv35_nocap/budget/L/0", RUN / "L/1", RUN / "L/2"]
CUTS = {
    "acc_pp": [1, 2, 3, 5],
    "error_ratio": [1.5, 2, 3, 4],
    "pred_d": [1, 2, 3, 4, 6],
    "pred_conf": [0.8, 0.9, 0.95],
}


def load(ids):
    hashes = []
    models = []
    for i, path in enumerate(DIRS):
        meta = json.loads((path / "result.json").read_text())
        src = path / "train_scores.csv"
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        assert meta["files"][src.name] == digest
        assert meta["config"]["seed"] == i and meta["config"]["budget_arm"] == "L"
        t = pd.read_csv(src, float_precision="round_trip").set_index(
            "beatmap_id", verify_integrity=True
        )
        np.testing.assert_array_equal(np.sort(t.index), ids)
        hashes.append(digest)
        models.append(
            (
                t.loc[ids, "score"].to_numpy(),
                np.exp(2 * t.loc[ids, "u"].to_numpy()),
                *meta["link"],
            )
        )
    return models, hashes


def train_stats(models, ai, bi, y):
    """Native per-seed derivative magnitudes before parameter Jacobians or cancellation."""
    prob, grad_d, grad_u, nll = 0.0, 0.0, 0.0, 0.0
    for d, var, log_a, c in models:
        inv = 1 / np.sqrt(0.5 * (var[ai] + var[bi]))
        x = (d[bi] - d[ai]) * inv
        a = np.exp(log_a)
        den = 1 + (a / 8 + c) * abs(x)
        z = a * x / den
        p = 1 / (1 + np.exp(-z))
        grad = abs(p - y) * a / (den * den)
        grad_d += 2 * grad * inv
        grad_u += grad * abs(x)
        prob += p
        nll += np.logaddexp(0, z) - y * z
    return tuple(v / len(models) for v in (prob, grad_d, grad_u, nll))


def audit():
    t = p4.load_records("train")
    expected = p4.manifest()["coverage"]["train"]
    ids, chart = np.unique(t.beatmap_id.to_numpy(), return_inverse=True)
    models, hashes = load(ids)
    d = np.mean([m[0] for m in models], axis=0)
    ell = t.loss.to_numpy(float)
    acc = 1 - np.exp(ell)
    passed = ell <= np.log1p(-0.965)
    groups = [
        idx
        for idx in t.groupby("player_id", sort=False).indices.values()
        if len(idx) > 1
    ]
    size = t.groupby("player_id").loss.transform("size").to_numpy()
    names = [
        "n",
        "w",
        "dan",
        "near",
        "reversal",
        "grad_d",
        "grad_u",
        "nll",
        "p90",
        "p90err",
    ]
    dan_count = 0
    sums = {}
    supported = {}
    active = {}
    for offset in range(0, len(groups), 500):
        subset = groups[offset : offset + 500]
        i, j = np.concatenate(
            [idx[np.array(np.triu_indices(len(idx), 1))] for idx in subset], axis=1
        )
        ai, bi = chart[i], chart[j]
        w = 2.0 / (size[i] - 1)
        y = 0.5 + 0.5 * np.sign(ell[j] - ell[i])
        pred = d[bi] - d[ai]
        pp = 100 * abs(acc[i] - acc[j])
        ratio = np.exp(abs(ell[i] - ell[j]))
        p, gd, gu, nll = train_stats(models, ai, bi, y)
        conf = np.maximum(p, 1 - p)
        rev = 0.5 - 0.5 * np.sign(pred) * (2 * y - 1)
        dan = passed[i] ^ passed[j]
        dan_count += int(dan.sum())
        near = (
            dan
            & (np.minimum(acc[i], acc[j]) >= 0.955)
            & (np.maximum(acc[i], acc[j]) <= 0.975)
        )
        info = np.stack(
            [
                np.ones_like(w),
                w,
                w * dan,
                w * near,
                w * rev,
                w * gd,
                w * gu,
                w * nll,
                w * (conf >= 0.9),
                w * (conf >= 0.9) * rev,
            ]
        )
        metrics = dict(acc_pp=pp, error_ratio=ratio, pred_d=abs(pred), pred_conf=conf)

        def update(key, mask, check=False):
            sums.setdefault(key, np.zeros(len(names)))
            sums[key] += info @ mask.astype(float)
            if check:
                charts = supported.setdefault(key, np.zeros(len(ids), bool))
                charts[ai[~mask]] = True
                charts[bi[~mask]] = True
                rows = active.setdefault(key, np.zeros(len(t), bool))
                rows[i[~mask]] = True
                rows[j[~mask]] = True

        update("all", np.ones(len(i), bool))
        for k, cuts in CUTS.items():
            for cut in cuts:
                update(f"{k}>={cut}", metrics[k] >= cut, True)
        for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, np.inf)]:
            binmask = (abs(pred) >= lo) & (abs(pred) < hi)
            update(f"d_{lo}_{hi}", binmask)
            update(f"d_{lo}_{hi}_under3pp", binmask & (pp < 3))
            update(f"d_{lo}_{hi}_ratio_under2", binmask & (ratio < 2))
    allvals = dict(zip(names, sums["all"]))
    np.testing.assert_allclose(
        [
            allvals["n"],
            allvals["w"],
            dan_count,
        ],
        [expected["pairs"], expected["comparable_records"], expected["dan_pairs"]],
    )
    results = {}
    for key, vals in sums.items():
        a = dict(zip(names, vals))
        entry = {k: v / allvals[k] for k, v in a.items()}
        entry.update(pairs=int(a["n"]), reversal_rate=a["reversal"] / a["w"])
        if key in supported:
            entry.update(
                lost_charts=int(expected["comparable_charts"] - supported[key].sum()),
                lost_records=int(expected["comparable_records"] - active[key].sum()),
                reversal_rate_kept=(allvals["reversal"] - a["reversal"])
                / (allvals["w"] - a["w"]),
            )
        results[key] = entry
    return dict(
        protocol=p4.PROTOCOL,
        split="train",
        hashes=hashes,
        units="All additive columns are shares of original totals. >= denotes removed comparisons. p90 marks mean native seed confidence >= .9. Gradients sum absolute derivatives over both endpoints and average seeds.",
        totals=allvals,
        groups=results,
    )


if __name__ == "__main__":
    report = audit()
    out = RUN / "curve/gaps.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["totals"])
    print(pd.DataFrame(report["groups"]).T.round(5).to_string())
