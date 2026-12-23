"""Reproduce training-only noise anchors and no-chart LOO controls on P4."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsmr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_eval import development_rows, validation_set  # noqa: E402
from dcr.cnn_performance_eval import evaluate, train_grid  # noqa: E402
from scripts.cnn_performance_train import TAU, OUTPUT, train  # noqa: E402


def noise_anchors(rows):
    """Fit h(x)=chart_offset+segment_offset on all comparable train rows."""
    if not rows.split.eq("train").all():
        raise ValueError("Training data only")
    sub = rows.loc[rows.player_id.duplicated(keep=False)]
    if sub.duplicated(["player_id", "beatmap_id"]).any():
        raise ValueError("Duplicate segment observations")
    u, c = [pd.factorize(sub[name])[0] for name in ("player_id", "beatmap_id")]
    n = len(sub)
    blocks = [sparse.csr_matrix((np.ones(n), (np.arange(n), ix))) for ix in (c, u)]
    design = sparse.hstack(blocks, format="csr") @ sparse.diags(
        1. / np.sqrt(np.r_[np.bincount(c), np.bincount(u)]))
    result = {}
    for power in (1, 2):
        y = -np.exp(sub.loss.to_numpy(dtype=np.float64) / power)
        sol = lsmr(design, y, atol=1e-10, btol=1e-10)
        if sol[1] not in (0, 1, 2):
            raise ArithmeticError("Fixed effect fit did not converge")
        v = float(np.mean((y - design @ sol[0])**2))
        result[str(power)] = dict(records=n, residual_variance=v, tau=math.sqrt(3*v)/math.pi)
    return result


def main():
    rows = development_rows(with_train=True)
    val = validation_set(rows)
    training = rows.loc[rows.split == "train"]
    result = noise_anchors(training)
    grid, other_grid = train_grid(training)
    dummy = {bid: (np.zeros(1), np.ones(1)) for bid in val.ids}
    for power in (1, 2):
        entry = result[str(power)]
        if not math.isclose(entry["tau"], TAU[power], rel_tol=1e-7):
            raise ValueError("Scale drift")
        metrics, _ = evaluate(training, val, dummy, power)
        assert abs(metrics["nll"] - math.log(2)) < 1e-10
        entry["constant"] = {k: metrics[k] for k in ("nll", "loo_mae_pp", "loo_rmse_pp", "loo_records")}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    train.dump(OUTPUT/"controls.json", dict(controls=result, record_grid=grid.tolist(),
                                             segment_grid=other_grid.tolist()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
