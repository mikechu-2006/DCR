"""Check convergence of the one duration coefficient on frozen HA and T scores."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_du_summary as du


def optimum(d, z, y, w):
    """Minimize beta=1 train loss in one coordinate with a fixed chart score."""
    wz = w * z

    def derivative(a):
        return wz @ (expit(d + a*z) - y)

    a = brentq(derivative, -5., 5., xtol=1e-11)
    if abs(derivative(a)) > 1e-9*w.sum():
        raise ValueError("Invalid training optimum")
    return a


def values(folder, part, ids, stats):
    csv = folder / f"{part}_scores.csv"
    if du.ext.sha(csv) != du.ext.read(folder / "result.json")["files"][csv.name]:
        raise ValueError("Changed chart scores")
    table = pd.read_csv(csv, float_precision="round_trip").set_index("beatmap_id", verify_integrity=True)
    np.testing.assert_array_equal(sorted(table.index), ids)
    chart = table.loc[ids]
    t = (np.log(chart.n_frames.to_numpy() / 100.) - stats["mean"]) / stats["std"]
    return chart.score.to_numpy(), t


def main():
    out = du.ROOT / "readout"
    report = du.ext.read(out / "du.json")
    stats = report["duration_scaler"]
    cv = du.CalibrationCV()
    ds = cv.val
    train_ids, pairs, w = du.training_data()
    ia, ib, y = pairs["ia"], pairs["ib"], pairs["y"]
    results = {}
    for arm, folder in (("HA", du.ROOT / "extension/50"), ("T", out / "T")):
        rows, losses = [], {}
        for s in range(3):
            path = folder / str(s)
            score, x = values(path, "train", train_ids, stats)
            val, xt = values(path, "val", ds.ids, stats)
            z, diff = x[ib]-x[ia], score[ib]-score[ia]
            delta = optimum(diff, z, y, w)
            a = report["endpoints"][arm][str(s)]["time_slope"]
            row = dict(seed=s, alpha_joint=a, alpha_frozen=a+delta)
            for key, shift in (("final", 0.), ("zero", -a), ("refit", delta)):
                d = diff+shift*z
                v = val+shift*xt
                train = float(np.average(np.logaddexp(0., d)-y*d, weights=w))
                loss = cv.crossfit(v, include_length=False)["global_loss"]
                losses.setdefault(key, []).append(loss)
                row[key] = dict(train=train, nll=float(np.average(loss, weights=ds.weight)))
            np.testing.assert_allclose(row["final"]["nll"], report["models"][arm]["score"]["by_seed"][str(s)])
            if row["refit"]["train"] > min(row[k]["train"] for k in ("final", "zero")) + 1e-12:
                raise ValueError("Refit increased training loss")
            rows.append(row)
        vals = {k: np.mean(v, axis=0) for k, v in losses.items()}
        comparisons = [("refit", "final"), ("zero", "final")]
        means = {k: {part: float(np.mean([r[k][part] for r in rows])) for part in ("train", "nll")}
                 for k in vals}
        results[arm] = dict(by_seed=rows, mean=means, account95=du.study.account_intervals(
            ds.account, ds.weight, vals, comparisons, du.study.DRAWS),
            leave_family=du.study.leave_family(cv.family[ds.ia], cv.family[ds.ib], ds.weight, vals, comparisons))
        print(arm, means, [(r["alpha_joint"], r["alpha_frozen"]) for r in rows], results[arm]["account95"])
    (out / "refit.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
