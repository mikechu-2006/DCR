"""Reproduce the manuscript's ranking tables and reliability plot from local scores.

Run from the repository root with the DCR Python environment. No network, fitting
on test, or model training. Only aggregated statistics and digests are printed.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from dcr import cnn_p4 as p4
import reproduce_report as old
from master_table_fixed180 import player_spearman
from scripts.cnn_sv35_length import account_intervals


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tables():
    ds = p4.evaluation("test")
    ids = np.array(ds.ids)
    a, b, w, y = ds.ia, ds.ib, ds.weight, ds.y
    front = p4.RUN_DIR / "gap_order/S24/front_scales"
    validation = front / "validation.budget.json"
    assert digest(validation) == json.loads((front / "test.json").read_text())["validation"]
    inputs = [validation, old.SPLIT, old.SCORES, p4.CHARTS, p4.FILES["test"]]
    frames = []
    for seed in "012":
        directory = front / "test/H60" / seed
        path = directory / "test_scores.csv"
        assert digest(path) == json.loads((directory / "meta.json").read_text())["test"]
        inputs.append(path)
        frame = pd.read_csv(path).set_index("beatmap_id", verify_integrity=True)
        frames.append(frame.loc[ids, ["score", "u"]].to_numpy())
    d, u = np.mean(frames, axis=0).T
    beta, eps, rho = json.loads(validation.read_text())["full"]["params"]["H60.ensemble"]["all"]
    assert rho == 0
    x = (d[b] - d[a]) / np.sqrt((np.exp(2*u[a]) + np.exp(2*u[b])) / 2)
    p = eps + (1 - 2*eps)*expit(beta*x)
    nll = np.average(-y*np.log(p) - (1-y)*np.log1p(-p), weights=w)
    assert round(nll, 6) == .481317 and len(w) == 788061
    print("Full test", len(w), beta, eps, nll)
    conf, outcome = np.maximum(p, 1-p), np.where(p >= .5, y, 1-y)
    print("Confidence bin lower edge, mean confidence, observed, weight share")
    for k in range(10,20):
        mask = (conf >= k/20) & (conf < (k+1)/20)
        if mask.any():
            print(k/20, *[np.average(z[mask], weights=w[mask]) for z in (conf,outcome)],
                  w[mask].sum()/w.sum())

    # Keep the original readouts' own development partition. Never calibrate them
    # on P4 validation charts which may have been seen by their encoders.
    scores = pd.read_csv(old.SCORES)
    val = scores.query("split == 'val'").set_index("beatmap_id", verify_integrity=True)
    val = val.loc[val.index.isin(p4.chart_table().index)].sort_index()
    print("Historical validation charts", len(val))
    assert len(val) == 1285
    rows = old.read_records(old.SPLIT)
    rows = rows.loc[rows.split.eq("val") & rows.beatmap_id.isin(val.index)]
    pairs = old.pairs(rows, {bid: i for i, bid in enumerate(val.index)})
    test = scores.query("split == 'test'").set_index("beatmap_id", verify_integrity=True).loc[ids]
    fitted, _ = old.fit_report_scores({"val": val, "test": test}, pairs)
    methods = {"H60": d, **{name: score for name, (_, score) in fitted.items()}}
    col = p4.RUN_DIR / "columnist/test_scores.csv"
    inputs.append(col)
    columnist = pd.read_csv(col).set_index("beatmap_id", verify_integrity=True).difficulty.reindex(ids).to_numpy()
    for common in (False, True):
        group = np.isfinite(columnist) if common else np.ones(len(ids), dtype=bool)
        keep = group[a] & group[b]
        print("Charts, comparisons", group.sum(), keep.sum())
        use = {"H60": d, "Columnist": columnist, "Sunny": methods["Sunny"],
               "Star": methods["osu! star rating"]} if common else methods
        hits = {}
        for name, score in use.items():
            assert np.isfinite(score[group]).all()
            hits[name] = (((1+np.sign(score[b]-score[a]))/2 == y)[keep]).astype(float)
            acc = np.average(hits[name], weights=w[keep])
            selected = ds.rows.loc[ds.rows.beatmap_id.isin(ids[group])]
            corr, _ = player_spearman(score, selected, ds.pos)
            print(name, 100*acc, corr)
        intervals = account_intervals(ds.account[keep], w[keep], hits,
                                      [("H60", k) for k in hits if k != "H60"], 2000)
        for name, bounds in intervals.items():
            print(name, np.array(bounds)*100)
    for path in inputs:
        print(digest(path), path.relative_to(ROOT))


if __name__ == "__main__":
    tables()
