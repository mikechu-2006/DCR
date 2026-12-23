"""Post-hoc audit of the 15 fixed P4 validation exports. No training or outer test."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_history_eval import SEEDS, development_rows, validation_set  # noqa: E402
from dcr.cnn_performance_eval import train_grid  # noqa: E402
from scripts import cnn_performance_summary as summary  # noqa: E402
from scripts.cnn_performance_train import OUTPUT, CNN19, train  # noqa: E402


def check_scalar(rows, d, power, ref):
    """Independent LOO reconstruction. A common intercept cancels on both sides."""
    x = -np.expm1(rows.loss)
    perf = rows.beatmap_id.map(d) - (1. - x)**(1. / power)
    player = perf.groupby(rows.player_id)
    theta = (player.transform("sum") - perf) / (player.transform("size") - 1)
    error = 100 * ((1. - (rows.beatmap_id.map(d) - theta).clip(lower=0.)**power).clip(0., 1.) - x)
    np.testing.assert_allclose([error.abs().mean(), np.sqrt((error**2).mean())], ref, atol=1e-9, rtol=0)


def measure_curve(val, table, power):
    gap = table.q99 - table.q95
    floor = .05**(1./power) - .01**(1./power)
    if not np.all(np.diff(table[["q95", "q97", "q98", "q99"]], axis=1) > 0):
        raise ValueError("Non-increasing difficulty curve")
    np.testing.assert_allclose(gap, table.gain_99_95, rtol=0, atol=1e-12)
    if (gap < floor - 1e-10).any() or not table.active_mass_97.between(0, 1).all():
        raise ValueError("Impossible gap or mass")
    def diff(s):
        return s.to_numpy()[val.ib] - s.to_numpy()[val.ia]
    return dict(floor=floor, gain_median=gap.median(), gain_p90=gap.quantile(.9),
                within_5pct_of_min=(gap <= 1.05 * floor).mean(),
                all_active_97=(table.active_mass_97 == 1).mean(),
                almost_all_active_97=(table.active_mass_97 >= .99).mean(),
                order_flip=np.average(diff(table.q95)*diff(table.q99) < 0, weights=val.weight))


def run():
    # Serialize integer seed keys in "matched" as in the remote JSON file.
    s = json.loads(json.dumps(summary.summarize(OUTPUT), allow_nan=False))
    remote = json.loads((OUTPUT/"summary.json").read_text())
    if s != remote:
        raise ValueError("Fresh local summary differs from archived HPC summary")
    for name, digest in s["common"]["sources"].items():
        if summary.digest(ROOT/name) != digest:
            raise ValueError(f"Different local source: {name}")
    records = development_rows(with_train=True)
    val = validation_set(records)
    rows = val.rows[val.rows.player_id.duplicated(keep=False)].copy()
    grid, _ = train_grid(records[records.split == "train"])
    stats, losses = {}, {}
    max_mem = 0.
    for arm, cfg in s["arms"].items():
        stats[arm] = []
        for seed in SEEDS:
            folder = OUTPUT/str(seed)/arm
            ck = torch.load(folder/"final.pt", weights_only=True, map_location="cpu")
            config = json.loads((folder/"config.json").read_text())
            events = [json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
            state = json.loads((folder/"result.json").read_text())
            if not config == ck["config"] == state["config"]:
                raise ValueError(f"Configuration mismatch at {folder}")
            if events[-1]["step"] != config["steps"] or events[-1]["views"] != config["views"]:
                raise ValueError(f"Incomplete training at {folder}")
            if not np.isfinite([[e["last_loss"],e["grad_norm"]] for e in events]).all():
                raise ValueError("Nonfinite training log")
            max_mem = max(max_mem, max(e["peak_gib"] for e in events))
            model = CNN19("A", seed, scale=.4)
            model.load_state_dict(ck["model"], strict=True)
            if not all(torch.isfinite(x).all() for x in model.parameters()):
                raise ValueError("Nonfinite model")
            table = pd.read_csv(folder/"val_scores.csv", float_precision="round_trip").set_index(
                "beatmap_id", verify_integrity=True).loc[val.ids]
            m = state["metrics"]
            for name, report in m["readouts"].items():
                measured = val.evaluate(table[name].to_dict())
                np.testing.assert_allclose([measured[k] for k in measured],
                                           [report[k] for k in measured], rtol=1e-6, atol=1e-9)
                loss = val.losses(table[name].to_numpy(), measured["beta"])
                losses.setdefault((arm, name), []).append(loss)
            if arm == "A":
                for p in (1, 2):
                    a = m["bt_scalar"][str(p)]
                    check_scalar(rows, table.score*a["scale"], p, [a["loo_mae_pp"], a["loo_rmse_pp"]])
            else:
                intercept = table.integrated + np.mean((1.-grid)**(1./cfg["power"]))
                check_scalar(rows, intercept, cfg["power"], [m["common_mae_pp"],m["common_rmse_pp"]])
                stats[arm].append(measure_curve(val, table, cfg["power"]))
    estimates = {a: pd.DataFrame(v).mean().to_dict() for a, v in stats.items() if v}
    diffs = {}
    for first, second in [
        (("E", "integrated"), ("A", "bt04")), (("E", "integrated"), ("A", "integrated")),
        (("E", "integrated"), ("C", "integrated")), (("E", "integrated"), ("D", "integrated")),
        (("C", "integrated"), ("B", "integrated")), (("D", "integrated"), ("B", "integrated")),
    ]:
        delta = np.subtract(losses[first], losses[second])
        per = np.average(delta, axis=1, weights=val.weight)
        diffs["/".join(first) + " minus " + "/".join(second)] = dict(
            by_seed=per.tolist(), mean=per.mean(), ci95=summary._interval(val, delta.mean(0)))
    out = dict(coverage=val.coverage, loo_records=len(rows), peak_gib=max_mem,
               curves=estimates, curve_seeds=stats, differences=diffs)
    train.dump(OUTPUT/"diagnostics.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "curve_seeds"}, indent=2))


if __name__ == "__main__":
    run()
