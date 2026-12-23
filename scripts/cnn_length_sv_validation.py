"""Validation-only check of effective scroll-speed changes and raw-chart access."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.cnn_history_train import digest, dump  # noqa: E402
from scripts import cnn_rf_summary as rf  # noqa: E402
from scripts.cnn_length_gaps import ROOT, _loo  # noqa: E402

ARMS = ("H60", "R60", "H16", "R16", "M", "L", "XL")
PAIRS = ("R60-H60", "R16-H16", "H60-H16", "H60-M", "H60-L", "H60-XL")


def bootstrap(ds, weights, series):
    """Pointwise account intervals at fixed validation scales."""
    mask = weights > 0
    codes = np.unique(ds.account[mask], return_inverse=True)[1]
    w = weights[mask]
    totals = np.stack([np.bincount(codes, weights=w)] +
                      [np.bincount(codes, weights=w*x[mask]) for x in series.values()], axis=1)
    rng = np.random.default_rng(20261216)
    draws = []
    for _ in range(40):
        samples = totals[rng.integers(len(totals), size=(50, len(totals)))].sum(axis=1)
        draws.append(samples[:, 1:] / samples[:, :1])
    limits = np.quantile(np.concatenate(draws), [.025, .975], axis=0)
    return dict(zip(series, limits.T.tolist(), strict=True))


def evaluate(ds, losses, scores, metrics, rates, lengths, families, flat):
    a, b = ds.ia, ds.ib
    any_sv = np.maximum(rates[a], rates[b]) >= 1
    one_sv = (rates[a] >= 1) != (rates[b] >= 1)
    long = (lengths[a] > 12000) & (lengths[b] > 12000)
    per_seed = {name: np.subtract(*(losses[k] for k in name.split("-"))) for name in PAIRS}
    diff = {name: x.mean(0) for name, x in per_seed.items()}
    # Order accuracy does not depend on the validation temperature.
    correct = {k: (.5 + .5 * np.sign(v[:, b]-v[:, a]) * (2*ds.y-1)).mean(0)
               for k, v in scores.items()}
    # y=1 means b was harder. Orient each mixed pair toward the frequent-SV chart.
    observed = np.where(rates[b] >= 1, ds.y, 1-ds.y)
    predicted = {}
    for arm, score in scores.items():
        beta = np.array([m["beta"] for m in metrics[arm]])
        prob = expit((score[:, b]-score[:, a])*beta[:, None]).mean(0)
        predicted[arm] = np.where(rates[b] >= 1, prob, 1-prob)
    bias = {k: p-observed for k, p in predicted.items()}
    both_flat = flat[a] & flat[b]
    assert not (both_flat & any_sv).any()
    groups = dict(flat=both_flat, occasional=~any_sv & ~both_flat,
                  any=any_sv, none=~any_sv, both=any_sv & ~one_sv, only=one_sv,
                  any_long=any_sv & long, any_other=any_sv & ~long,
                  only_long=one_sv & long, only_other=one_sv & ~long,
                  any_ge_0_5=np.maximum(rates[a], rates[b]) >= .5,
                  any_ge_2=np.maximum(rates[a], rates[b]) >= 2)
    result = {}
    for name, mask in groups.items():
        w = ds.weight * mask
        wt = w / w.sum()
        result[name] = row = dict(
            pairs=int(mask.sum()), accounts=int(np.unique(ds.account[mask]).size),
            share=float(w.sum()/ds.weight.sum()),
            nll={k: float(np.mean(x, axis=0) @ wt) for k, x in losses.items()},
            accuracy={k: float(x @ wt) for k, x in correct.items()},
            delta={k: float(x @ wt) for k, x in diff.items()},
            by_seed={k: (x @ wt).tolist() for k, x in per_seed.items()},
            ci_95=bootstrap(ds, w, diff),
            leave_one_family_out={k: _loo(a, b, w, families, x) for k, x in diff.items()})
        if name.startswith("only"):
            row["difficult"] = dict(observed=float(observed @ wt), **{k: float(p @ wt) for k, p in predicted.items()})
            row["bias"] = {k: float(x @ wt) for k, x in bias.items()}
            row["bias_ci_95"] = bootstrap(ds, w, bias)
            row["bias_leave_one_family_out"] = {k: _loo(a, b, w, families, x) for k, x in bias.items()}
    parts = [result[name] for name in ("flat", "occasional", "any")]
    assert sum(row["pairs"] for row in parts) == len(ds.y)
    for k, values in diff.items():
        np.testing.assert_allclose(sum(row["share"]*row["delta"][k] for row in parts),
                                   np.average(values, weights=ds.weight), rtol=0, atol=1e-12)
    return result


def main():
    data = rf.base.data
    val = rf.base.validation_set(rf.base.development_rows())
    sets = dict(dan=rf.target_set(val, .965), validation=val)
    cache = data.ChartCache(data.CACHE_DIR)
    if cache.index["split_sha256"] != digest(data.SPLIT):
        raise ValueError("Mismatched P4 cache")
    table = pd.read_csv(data.RUN_DIR / "val_features.csv").set_index("beatmap_id", verify_integrity=True).loc[val.ids]
    lengths = table.n_frames.to_numpy()
    np.testing.assert_array_equal(lengths, [cache.frames[i] for i in val.ids])
    def sv_inputs(i):
        sv, pulse = cache.batch([i])[0][0, 17:19, :cache.frames[i]].numpy()
        return pulse.sum(), np.count_nonzero(sv) == 0

    pulses, unit_speed = map(np.asarray, zip(*(sv_inputs(i) for i in val.ids)))
    flat = unit_speed & (pulses <= 1)
    rates = pulses / (lengths/100)
    families = table.beatmapset_id.to_numpy()
    metrics, losses = ({k: {a: [] for a in ARMS} for k in sets} for _ in range(2))
    scores = {}
    for arm in ARMS:
        rows = []
        for seed in range(3):
            path = ROOT / str(seed) / arm
            info = rf.load_row(path, seed, arm, "joint")
            rf.read_scores(path, info, sets, lengths, metrics, losses)
            df = pd.read_csv(path / "val_scores.csv", float_precision="round_trip")
            rows.append(df.set_index("beatmap_id").loc[val.ids, "score"].to_numpy())
        scores[arm] = np.stack(rows)
    out = dict(split="val", target=.965, seeds=[0, 1, 2], charts=len(rates), metrics=metrics,
               flat_charts=int(flat.sum()), frequent_charts=int((rates >= 1).sum()),
               frequent_families=int(np.unique(families[rates >= 1]).size),
               notes=["Frequent SV means at least one channel-18 pulse per second over the full chart.",
                      "Flat requires two charts with channel 17 always zero and at most one pulse each.",
                      "Flat, occasional and any form a partition. This is not a constant-speed mod intervention.",
                      "any and only refer to at least one and exactly one frequent-SV chart, respectively.",
                      "long means both charts exceed 120 s. other means at least one chart is at most 120 s.",
                      "NLL and probabilities are seed averages with each seed's original calibration.",
                      "Bias is predicted minus observed probability of the frequent-SV chart being harder.",
                      "Intervals use 2000 account draws with fixed scales and omit training uncertainty."])
    for key, ds in sets.items():
        out[key] = evaluate(ds, losses[key], scores, metrics[key], rates, lengths, families, flat)
        print(key, out[key]["any"]["nll"], out[key]["only"]["difficult"])
    path = ROOT / "length_test/sv_val.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, out)


if __name__ == "__main__":
    main()
