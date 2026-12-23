"""Rebuild the locked A995 C training cohort, then refit its cross-player Oracle."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_period_plan as plan
from scripts import cnn_sv35_oracle_sampling_fit as fit

po = fit.po
KEY = "a995_c"
META = plan.ROOT / "plans/C/plans.json"


def cohort():
    meta = json.loads(META.read_text())
    assert meta["protocol"] == po.p4.PROTOCOL and meta["manifest"] == plan.train.digest(
        po.p4.SPLIT_INFO
    )
    assert (
        meta["rule"] == "C"
        and meta["threshold"] == 120
        and meta["base"] == 5
        and not meta["hard_ge6"]
    )
    raw = po.p4.load_records("train")
    ha, hashes = plan.reference()
    assert hashes == meta["ha50"]
    rows = raw.sort_values(["player_id", "beatmap_id"]).reset_index(drop=True)
    rows["score"] = rows.beatmap_id.map(ha)
    seg, _, _, drop = plan.masks(rows)
    assert drop["C"].sum() == meta["removed"] == 707
    kept = raw[~raw.player_id.isin(rows.player_id[drop["C"][seg]])].reset_index(
        drop=True
    )
    assert po.p4.rows_hash(kept) == meta["train"]
    assert len(kept) == meta["inventory"]["records"]
    return kept, ha


def read():
    rows, ha = cohort()
    groups = rows.groupby("player_id", sort=False)
    a, b = np.concatenate(
        [
            idx[np.array(np.triu_indices(len(idx), 1))]
            for idx in groups.indices.values()
            if len(idx) > 1
        ],
        axis=1,
    ).astype(np.int32)
    loss = rows.loss.to_numpy(float)
    w = 2.0 / (groups.beatmap_id.transform("size").to_numpy()[a] - 1)
    y = ((1 + np.sign(loss[b] - loss[a])) * 0.5).astype(np.float32)
    meta = json.loads(META.read_text())["inventory"]
    assert len(a) == meta["pairs"] == 4272793 and abs(w.sum() - meta["mass"]) < 1e-7
    chart, ids = pd.factorize(rows.beatmap_id, sort=True)
    user, accounts = pd.factorize(rows.player_id_base, sort=True)
    fold = (
        pd.util.hash_pandas_object(
            pd.Series(accounts).astype(str), index=False
        ).to_numpy()
        % po.K
    ).astype(np.int8)
    assert np.array_equal(user[a], user[b])
    rows["chart"] = chart.astype(np.int32)
    rows["fold"] = fold[user]
    rows["high"] = False
    assert rows.groupby("player_id").fold.nunique().max() == 1
    return (
        (rows.chart.to_numpy()[a], rows.chart.to_numpy()[b], fold[user[a]], y, w),
        rows,
        ha.loc[ids].to_numpy(),
    )


def main():
    (a, b, f, y, w), _, ha = read()
    n = len(ha)
    print("C cohort verified", n, len(a), w.sum(), flush=True)
    records = []
    diagnostics = []
    total = loss = 0.0
    for k in range(po.K):
        ca = f == (k + 1) % po.K
        ev = f == k
        tr = ~(ca | ev)
        edges = tuple(v[tr] for v in (a, b, y, w))
        # Only positive support is used in the PMF pipeline.
        support = np.bincount(edges[0], minlength=n) + np.bincount(
            edges[1], minlength=n
        )
        ok = (support[a] > 0) & (support[b] > 0)
        ca &= ok
        ev &= ok
        d0, _, _ = po.fit_chart(n, edges)
        d, u, diag = po.fit_chart(n, edges, d0)
        x, t = po.oriented(d, u, a[ca], b[ca], y[ca])
        beta, _, _ = po.calibrate(x, t, w[ca], "bt")
        x, t = po.oriented(d, u, a[ev], b[ev], y[ev])
        loss += w[ev] @ (np.logaddexp(0.0, -beta * x) + t * beta * x)
        total += w[ev].sum()
        diagnostics.append(
            dict(
                fold=k,
                fit=int(tr.sum()),
                cal=int(ca.sum()),
                eval=int(ev.sum()),
                beta=beta,
                **diag,
            )
        )
        records.append((d, u, support, beta))
        print(diagnostics[-1], flush=True)
        del edges
    report = dict(
        protocol=KEY,
        pairs=len(a),
        source=plan.train.digest(META),
        folds=diagnostics,
        results=dict(all=dict(nll=dict(du_bt=loss / total), weight=total / w.sum())),
    )
    (po.ROOT / (KEY + ".json")).write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    d, u, count, beta = map(np.stack, zip(*records))
    np.savez_compressed(
        fit.ROOT / (KEY + ".npz"), d=d, u=u, count=count, beta=beta, **fit.metadata(KEY)
    )


if __name__ == "__main__":
    main()
