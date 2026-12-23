"""Equal grid sizes for exponent 1 and 2, selected on disjoint mapsets within validation."""
from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_history_train import dump  # noqa: E402
from dcr.cnn_history_eval import paired_contrast  # noqa: E402
from scripts.cnn_history_coverage import DETAILS, GRID  # noqa: E402
from scripts.cnn_history_memory_probe import validation  # noqa: E402
from scripts.cnn_history_pool_groups import FOLD_SEED  # noqa: E402
from scripts.cnn_history_pool_mapsets import mapset, FOCUS  # noqa: E402
from scripts.master_table_fixed180 import fit_beta  # noqa: E402

DEST = ROOT / "runs/cnn_history/explore"
BASE = "p2_0.1"


def blocks(val):
    sums = pd.read_csv(ROOT / "manifests/report_charts.csv.gz").set_index("beatmap_id").checksum
    sets = np.array([mapset(i, sums.at[i]) for i in val.ids])
    unique, inv = np.unique(sets, return_inverse=True)
    if len(unique) != 1274:
        raise ValueError("Unexpected mapset count")
    fold = (np.random.default_rng(FOLD_SEED).permutation(len(unique)) % 5)[inv]
    lo = np.minimum(fold[val.ia], fold[val.ib])
    hi = np.maximum(fold[val.ia], fold[val.ib])
    coverage = np.zeros_like(lo)
    for i, j in combinations_with_replacement(range(5), 2):
        held = (lo == i) & (hi == j)
        fit = ~np.isin(lo, (i, j)) & ~np.isin(hi, (i, j))
        def groups(mask):
            return np.unique(sets[np.r_[val.ia[mask], val.ib[mask]]])
        if np.intersect1d(groups(held), groups(fit)).size or not fit.any() or not held.any():
            raise ValueError(f"Bad split {i} {j}")
        coverage[held] += 1
        yield (i, j), held, fit
    if not (coverage == 1).all():
        raise ValueError("Expected each validation pair once")


def main():
    val = validation(legacy=True)
    tables = [pd.read_csv(DEST / f"coverage_{s}.csv", index_col=0).loc[val.ids] for s in range(3)]
    for s, table in enumerate(tables):
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError(f"Invalid data for seed {s}")
        archive = pd.read_csv(DEST / f"pool_cpu/{s}/joint/E.csv", index_col=0).loc[val.ids]
        for name in set(GRID) & set(archive):
            np.testing.assert_allclose(table[name], archive[name], rtol=0, atol=1e-4)
    grid = {k: np.stack([t[k].to_numpy() for t in tables]) for k in GRID}
    family = {f"p{p}": [k for k, (power, _) in GRID.items() if power == p] for p in (1, 2)}
    names = [*grid, *family]
    scores = {k: np.full((3, len(val.y)), np.nan) for k in names}
    selections = []
    for key, held, fit in blocks(val):
        train = {}
        ia, ib, y, w = val.ia[fit], val.ib[fit], val.y[fit], val.weight[fit]
        for name, candidates in grid.items():
            losses = []
            for s, d in enumerate(candidates):
                beta = fit_beta(d, ia, ib, y, w)
                values = val.losses(d, beta)
                scores[name][s, held] = values[held]
                losses.append(float(np.average(values[fit], weights=w)))
            train[name] = float(np.mean(losses))
        chosen = {}
        for kind, options in family.items():
            chosen[kind] = min(options, key=lambda k: (train[k], k))
            scores[kind][:, held] = scores[chosen[kind]][:, held]
        selections.append(dict(block=key, chosen=chosen, fit_nll=train))
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError("Incomplete block predictions")
    short = tables[0].n_frames.to_numpy() <= 12000
    short_pairs = short[val.ia] & short[val.ib]
    removed = [val.pos[i] for i in FOCUS]
    keep = ~np.isin(val.ia, removed) & ~np.isin(val.ib, removed)
    def metric(x):
        all_nll = np.average(x, weights=val.weight, axis=1)
        return dict(nll=float(all_nll.mean()), by_seed=all_nll.tolist(),
                    no_two=float(np.average(x[:, keep], weights=val.weight[keep], axis=1).mean()))
    comparisons = {f"{k}-{ref}": paired_contrast(val, scores[k]-scores[ref], short_pairs)
                   for k, ref in [("p2", "p1"), ("p2", BASE), ("p1", BASE),
                                  ("p2_0.2", "p1_0.01"), ("p2_0.2", BASE)]}
    coverage = {}
    fields = ["n_active", "effective", "max_grad", "segments", "seconds", "time_share",
              "note_share", "top90", "top90_seconds"]
    all_rows = pd.concat(tables)
    for k in DETAILS:
        c = all_rows[[f"{k}/{field}" for field in fields]].copy()
        c.columns = fields
        coverage[k] = dict(median=c.median().to_dict(), p10=c.quantile(.1).to_dict(),
                           p90=c.quantile(.9).to_dict(),
                           single=int((c.n_active == 1).sum()), over_half=int((c.max_grad > .5).sum()))
    summary = dict(choices={k: dict(Counter(c["chosen"][k] for c in selections)) for k in family},
                   selections=selections, contrasts=comparisons, coverage=coverage,
                   metrics={k: metric(s) for k, s in scores.items()})
    dump(DEST / "threshold_cv.json", summary)
    print(summary["choices"])
    for k in (*DETAILS, "p1", "p2"):
        print(k, summary["metrics"][k])
    print("p2-p1", comparisons["p2-p1"])


if __name__ == "__main__":
    main()
