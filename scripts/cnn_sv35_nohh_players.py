"""Matched training-objective check on held-out accounts, known charts, train split only."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_player_oracle as oracle, cnn_sv35_length as stats
from dcr import cnn_p4_nocap as nc

ROOT = oracle.p4.RUN_DIR / "nohh"
ARMS = ("a995", "nohh", "nocap")


def edges():
    rows = nc.load_records("train")
    hi = rows.loss.to_numpy(float) < np.log1p(-0.995)
    pd.testing.assert_frame_equal(
        rows[~hi].reset_index(drop=True), oracle.p4.load_records("train"), check_exact=True
    )
    groups = rows.groupby("player_id", sort=False)
    n = groups.loss.transform("size").to_numpy()
    low = pd.Series(~hi).groupby(rows.player_id).transform("sum").to_numpy()
    i, j = np.concatenate(
        [
            ix[np.array(np.triu_indices(len(ix), 1))].astype(np.int32)
            for ix in groups.indices.values()
            if len(ix) > 1
        ],
        axis=1,
    )
    c, ids = pd.factorize(rows.beatmap_id, sort=True)
    user, acc = pd.factorize(rows.player_id_base, sort=True)
    fold = (pd.util.hash_pandas_object(pd.Series(acc).astype(str), index=False).to_numpy() % oracle.K).astype(
        np.int8
    )
    ell = rows.loss.to_numpy(float)
    high = hi[i].astype(np.int8) + hi[j]
    assert [int((high <= k).sum()) for k in range(3)] == [4920549, 7608061, 9781009]
    base = 2.0 / np.maximum(1, low[i] - 1)
    assert np.isclose(base[high == 0].sum(), 249978)
    return (
        c[i].astype(np.int32),
        c[j].astype(np.int32),
        ((1 + np.sign(ell[j] - ell[i])) * 0.5).astype(np.float32),
        base,
        2.0 / (n[i] - 1),
        user[i].astype(np.int32),
        fold[user[i]],
        high,
        len(ids),
    )


def run():
    a, b, y, base, w, user, fold, high, n = edges()
    report = dict(folds=[], rd=oracle.RD)
    summary = []
    for f in range(oracle.K):
        held = (fold == f) & (high == 0)
        cal = (fold == (f + 1) % oracle.K) & (high == 0)
        tr = (fold != f) & (fold != (f + 1) % oracle.K)
        old = tr & (high == 0)
        covered = np.bincount(a[old], minlength=n) + np.bincount(b[old], minlength=n) > 0
        support = covered[a] & covered[b]
        ev = held & support
        ca = cal & support
        row = dict(fold=f, eval=int(ev.sum()), cal=int(ca.sum()), models={})
        report["folds"].append(row)

        def aggregate(values):
            return np.bincount(user[ev], weights=base[ev] * values, minlength=int(user.max() + 1))

        result = dict(mass=aggregate(1.0))
        for idx, arm in enumerate(ARMS):
            fit = tr & (high <= idx)
            weight = base if not idx else w
            data = (a[fit], b[fit], y[fit], weight[fit])
            d, u, diag = oracle.fit_chart(n, data)
            del data
            cx, cy = oracle.oriented(d, u, a[ca], b[ca], y[ca])
            beta = oracle.calibrate(cx, cy, base[ca], "bt")[0]
            raw = d[b[ev]] - d[a[ev]]
            z = beta * raw
            loss = np.logaddexp(0.0, z) - y[ev] * z
            result[arm] = aggregate(loss)
            result[arm + "_acc"] = aggregate((np.sign(raw) + 1) / 2 == y[ev])
            row["models"][arm] = dict(
                beta=beta, fit=int(fit.sum()), nll=float(np.average(loss, weights=base[ev])), **diag
            )
            print(f, arm, row["models"][arm], flush=True)
        summary.append(result)
    mass = sum(x.pop("mass") for x in summary)
    use = mass > 0
    vals = {k: sum(x[k] for x in summary)[use] / mass[use] for k in summary[0]}
    report["means"] = {k: float(np.average(v, weights=mass[use])) for k, v in vals.items()}
    pairs = [
        (lhs + s, rhs + s)
        for lhs, rhs in (("nohh", "a995"), ("nohh", "nocap"), ("nocap", "a995"))
        for s in ("", "_acc")
    ]
    report["account95"] = stats.account_intervals(np.arange(use.sum()), mass[use], vals, pairs, 5000)
    report["coverage"] = float(mass.sum() / base[high == 0].sum())
    report["eval_pairs"] = sum(x["eval"] for x in report["folds"])
    report["accounts"] = int(use.sum())
    ref = json.loads((oracle.ROOT / "a995.json").read_text())
    np.testing.assert_allclose(report["means"]["a995"], ref["results"]["all"]["nll"]["d_bt"], atol=1e-7)
    print(report["means"], report["account95"], flush=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "players.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    run()
