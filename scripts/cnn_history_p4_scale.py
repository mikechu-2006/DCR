"""Validation scale scan on frozen 5 Hz p2_0.1 models. No fitting beyond beta."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr import cnn_history_data as data  # noqa: E402
from dcr import cnn_history_train as train  # noqa: E402
from dcr.cnn_history_eval import paired_contrast  # noqa: E402
from scripts import cnn_history_p4_cpu as pilot  # noqa: E402
from scripts.cnn_history_coverage import roots  # noqa: E402
from scripts.cnn_history_paths import validation  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402

CANDIDATES = {
    1: (.0025, .005, .01, .02, .04, .08, .16, .32, .64, 1.28, 2.56, 5.12, 10.24),
    2: (.05, .1, .2, .3, .4, .6, .8, 1.2, 1.6, 2.4, 3.2, 4.8, 8., 16.),
}
GRID = {f"p{k}_{a:g}": (k, a) for k, values in CANDIDATES.items() for a in values}
BASE = "p2_0.1"
DETAILS = (BASE, "p2_0.3", "p2_2.4", "mean")


def coverage(x, p, row):
    """Counts and union of receptive fields for bins carrying 90% of dD/dr."""
    t = np.flatnonzero(p)
    result = {}
    for name in DETAILS:
        g = p[t] if name == "mean" else p[t] * np.maximum(x[t]-row[name], 0)
        g = g / g.sum()
        order = np.argsort(-g, kind="stable")
        n = np.searchsorted(g[order].cumsum(), .9) + 1
        centers = np.sort(t[order[:n]])
        left, right = np.maximum(centers-12, 0), np.minimum(centers+13, len(x))
        frames = (right - np.maximum(left, np.r_[0, right[:-1]])).sum()
        result[name] = dict(effective=float(1/(g @ g)), active=float(np.mean(g > 0)),
                            top90=int(n), top90_field=float(frames / len(x)))
    return result


@torch.no_grad()
def evaluate(folder, cache, val):
    report = json.loads((folder / "summary.json").read_text())
    if report["split_sha256"] != train.digest(data.SPLIT) or report["script_sha256"] != train.digest(pilot.__file__):
        raise ValueError(f"Wrong split or model code in {folder}")
    model = pilot.Compact().eval()
    path = folder / f"{BASE}.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    scores, fields = {}, []
    for ids in train.groups(val.ids, cache.frames, pilot.MAX_BINS):
        x, _, p, lengths = cache.batch(ids)
        r = model.local(x, lengths).double().numpy()
        for bid, xx, pp, n in zip(ids, r, p.double().numpy(), lengths.tolist()):
            pos = pp > 0
            row = roots(xx[pos], pp[pos], grid=GRID)
            row["mean"] = float(np.average(xx, weights=pp))
            scores[bid] = row
            fields.append(coverage(xx[:n], pp[:n], row))
    table = pd.DataFrame.from_dict(scores, orient="index").loc[val.ids]
    archive = pd.read_csv(folder / f"{BASE}.csv", index_col="beatmap_id").loc[val.ids]
    if list(archive) != report["pools"] or BASE not in archive:
        raise ValueError("Incomplete archive")
    for name in archive:
        np.testing.assert_allclose(table[name], archive[name], rtol=0, atol=3e-5)
    medians = {k: {f: float(np.median([a[k][f] for a in fields])) for f in fields[0][k]} for k in DETAILS}
    metrics = {k: val.evaluate(table[k].to_dict()) for k in table}
    losses = {k: val.losses(table[k].to_numpy(), metrics[k]["beta"]) for k in DETAILS}
    return dict(checkpoint=train.digest(path), metrics=metrics, chart_medians=medians), losses, table


def account_cv(val, tables, short_pairs):
    """Select one threshold per family using only the other four account folds."""
    if val.split != "val":
        raise ValueError("Calibration is restricted to validation")
    seed = 20261213
    n = val.coverage["comparable_accounts"]
    folds = (np.random.default_rng(seed).permutation(n) % 5)[val.account]
    families = {f"p{k}": [key for key, v in GRID.items() if v[0] == k] for k in CANDIDATES}
    scores = {name: np.full((len(tables), len(val.y)), np.nan) for name in (*DETAILS, *families)}
    selection = []
    for fold in range(5):
        held, fit = folds == fold, folds != fold
        if np.intersect1d(val.account[fit], val.account[held]).size or not held.any():
            raise ValueError("Invalid account split")
        ia, ib, y, w = val.ia[fit], val.ib[fit], val.y[fit], val.weight[fit]
        train_nll, betas, holdout = {}, {}, {}
        for name in (*GRID, "mean"):
            models = [t[name].to_numpy() for t in tables]
            betas[name] = [fit_beta(d, ia, ib, y, w) for d in models]
            v = np.stack([val.losses(d, b) for d, b in zip(models, betas[name])])
            train_nll[name] = float(np.average(v[:, fit], weights=w, axis=1).mean())
            holdout[name] = v[:, held]
        chosen = {family: min(options, key=train_nll.get) for family, options in families.items()}
        for name in scores:
            scores[name][:, held] = holdout[chosen.get(name, name)]
        selection.append(dict(fold=fold, accounts=len(np.unique(val.account[held])),
                              pairs=int(held.sum()), chosen=chosen,
                              beta={k: betas[chosen.get(k, k)] for k in scores}))
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Incomplete validation predictions")
    metrics = {k: np.average(v, weights=val.weight, axis=1).tolist() for k, v in scores.items()}
    contrasts = {f"{a}-{b}": paired_contrast(val, scores[a] - scores[b], short_pairs)
                 for a, b in (("p2", BASE), ("p2", "p1"), ("p2", "mean"), ("p2_0.3", BASE))}
    return dict(seed=seed, folds=selection, by_seed=metrics, contrasts=contrasts,
                mean_record_nll={k: float(np.mean(v)) for k, v in metrics.items()})


def main():
    val = validation()
    source = data.ChartCache(data.CACHE_DIR)
    if source.index["split_sha256"] != train.digest(data.SPLIT):
        raise ValueError("Wrong cache")
    cache = pilot.Binned(source, val.ids)
    short = np.array([source.frames[i] <= 12000 for i in val.ids])
    short_pairs = short[val.ia] & short[val.ib]
    del source
    dest = data.RUN_DIR / "cpu_pilot"
    report = {}
    for budget in (10000, 30000, 100000):
        folder = dest / f"budget_{budget}"
        summary = json.loads((folder / "validation.json").read_text())
        if summary["budget"] != budget or summary["seeds"] != [0, 1, 2] or summary["split"] != "val":
            raise ValueError(f"Unexpected training plan in {folder}")
        results, losses, tables = zip(*(evaluate(folder / f"seed_{seed}", cache, val) for seed in range(3)))
        means = {name: float(np.mean([r["metrics"][name]["nll"] for r in results]))
                 for name in results[0]["metrics"]}
        contrasts = {f"{a}-{b}": paired_contrast(val, np.stack([v[a]-v[b] for v in losses]), short_pairs)
                     for a, b in (("p2_0.3", BASE), ("p2_2.4", BASE), ("mean", BASE), ("p2_2.4", "mean"))}
        report[budget] = dict(seeds=results, mean_record_nll=means, contrasts=contrasts)
        print(budget, {k: round(v, 6) for k, v in means.items()}, flush=True)
        if budget == 100000:
            report[budget]["account_cv"] = account_cv(val, tables, short_pairs)
            print("account_cv", report[budget]["account_cv"]["mean_record_nll"], flush=True)
    train.dump(dest / "readout_scale.json", report)


if __name__ == "__main__":
    main()
