"""P4 validation on comparisons with exactly one chart reaching the target ACC."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from dcr.cnn_history_eval import EvalSet
from scripts.master_table_fixed180 import pairs


def _calibrate(d, y, weight):
    """Match the frozen target-ACC probe's bounded record-NLL calibration."""
    def slope(beta):
        return np.sum(weight * d * (expit(beta * d) - y))

    if slope(1e-6) >= 0:
        return 1e-6
    if slope(1e3) <= 0:
        return 1e3
    return brentq(slope, 1e-6, 1e3)


class TargetSet(EvalSet):
    """Retain all chart indices and pre-filter weights, filtering only pairs."""

    def __init__(self, val: EvalSet, q: float):
        if val.split != "val" or not 0 < q < 1:
            raise ValueError("Expected a validation set and 0 < q < 1")
        self.q = float(q)
        self.split, self.rows, self.ids, self.pos = val.split, val.rows, val.ids, val.pos
        passed = self.rows.loss.to_numpy() <= np.log1p(-self.q)
        # Reuse the player-segment order and upper triangle in EvalSet. With
        # binary failure as loss, pairs on the same side have y = 0.5.
        table = pairs(self.rows.assign(loss=(~passed).astype(np.int8)), self.pos)
        if not (np.array_equal(table["ia"], val.ia) and np.array_equal(table["ib"], val.ib)):
            raise ValueError("Unmatched validation pair order")
        keep = self.mask = table["y"] != .5
        if not keep.any() or not np.array_equal(table["y"][keep], val.y[keep]):
            raise ValueError("No target pairs or inconsistent validation labels")
        self.ia, self.ib, self.y = val.ia[keep], val.ib[keep], val.y[keep]
        self.weight = val.weight[keep]
        # Densify the surviving account IDs for account-level bootstrap draws.
        accounts, self.account = np.unique(val.account[keep], return_inverse=True)
        self.coverage = dict(
            q=self.q, charts=len(self.ids), records=len(self.rows), pairs=len(self.y),
            participating_charts=len(np.unique(np.r_[self.ia, self.ib])),
            comparable_segments=len(np.unique(table["player"][keep])),
            accounts=len(accounts), comparable_accounts=len(accounts),
            weight=float(self.weight.sum()), share=float(self.weight.sum() / val.weight.sum()),
        )

    def evaluate(self, scores: dict[int, float], beta=None):
        d = self.vector(scores)
        diff = d[self.ib] - d[self.ia]
        if beta is None:
            beta = _calibrate(diff, self.y, self.weight)
        if not np.isfinite(beta) or beta <= 0:
            raise ValueError("Invalid target-pair scale")
        correct = .5 + .5 * np.sign(diff) * (2 * self.y - 1)
        return dict(beta=float(beta),
                    nll=float(np.average(self.losses(d, beta), weights=self.weight)),
                    acc_record=float(np.average(correct, weights=self.weight)))


def target_set(val: EvalSet, q: float = .965) -> TargetSet:
    return TargetSet(val, q)
