"""Post-hoc P4 validation diagnostics for SV, Kiai and the direct OD term."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_input_summary import base, exp, read_results  # noqa: E402

CHART = 1315053  # Kai Dan [Daitatsujin], selected after the mapset sensitivity check.


def stats(val, delta, mask):
    w = val.weight[mask]
    by_seed = np.average(delta[:, mask], weights=w, axis=1)
    share = w.sum() / val.weight.sum()
    return dict(pairs=int(mask.sum()), share=float(share), by_seed=by_seed.tolist(),
                mean=float(by_seed.mean()), contribution=float(share * by_seed.mean()))


@torch.no_grad()
def diagnose():
    root = exp.OUTPUT
    val = base.validation_set(base.development_rows())
    seeds = base.SEEDS
    common, runs, lengths, metrics, losses = read_results(root, seeds, val, exp.OD_TABLE)
    cache = base.data.ChartCache(base.data.CACHE_DIR)
    if (base.digest(base.data.CACHE_DIR / "index.json") != common["cache_sha256"]
            or [cache.frames[i] for i in val.ids] != lengths.tolist()):
        raise ValueError("Wrong P4 input cache")
    _, families = base.validation_features(val, lengths, base.data.RUN_DIR / "val_features.csv")
    primary = {arm: np.asarray(values) for arm, values in losses["score"].items()}
    # Channel 18 can include an initial timing event. Count occupied frames, not raw timing lines.
    pulses = np.array([int(cache.batch([i])[0][0, 18].sum()) for i in val.ids])
    count = np.maximum(pulses[val.ia], pulses[val.ib])
    bins = [(0, 1), (2, 9), (10, 99), (100, np.inf)]
    sv = {}
    remove_sv = primary["no_scroll"] - primary["full"]
    for lo, hi in bins:
        mask = (count >= lo) & (count <= hi)
        sv[str(lo)] = dict(charts=int(((pulses >= lo) & (pulses <= hi)).sum()),
                            with_kiai=stats(val, remove_sv, mask),
                            without_kiai=stats(val, primary["no_scroll_kiai"] - primary["no_kiai"], mask))
    cutoffs = {str(c): dict(below=stats(val, remove_sv, count < c),
                            above_or_equal=stats(val, remove_sv, count >= c)) for c in (50, 100, 200)}

    ix = val.pos[CHART]
    left = val.ia == ix
    touch = left | (val.ib == ix)
    family = families == families[ix]
    delta = primary["no_kiai"] - primary["full"]
    kiai = dict(chart=CHART, mapset=int(families[ix]), involving_chart=stats(val, delta, touch),
                without_chart=stats(val, delta, ~touch),
                without_set=stats(val, delta, ~(family[val.ia] | family[val.ib])))

    def oriented_mean(prob):
        # y = 1 when the chart on the right has higher player loss.
        return float(np.average(np.where(left, 1 - prob, prob)[touch], weights=val.weight[touch]))

    kiai["observed"] = oriented_mean(val.y)
    kiai["predicted"] = {"full": [], "no_kiai": []}
    kiai["cpu_fp32_off_minus_on"] = []
    x, _, p, n = cache.batch([CHART])
    off = x.clone()
    off[:, 19] = 0
    table = pd.read_csv(exp.OD_TABLE, float_precision="round_trip").set_index("beatmap_id")
    od = table.loc[val.ids, "od"].to_numpy()
    scaler = common["scaler"]
    z = ((od - scaler["mean"]) / scaler["std"]).astype(np.float32)
    direct = []
    for j, seed in enumerate(seeds):
        for arm in ("full", "no_kiai", "od_head"):
            folder = root / str(seed) / arm
            frame = pd.read_csv(folder / "val_scores.csv", float_precision="round_trip")
            d = val.vector(frame.set_index("beatmap_id").score.to_dict())
            beta = metrics["score"][arm][j]["beta"]
            if arm == "od_head":
                # Retain the trained backbone and beta, removing only the learned alpha*z.
                shift = np.float32(runs[seed]["od_slope"][arm]) * z
                direct.append(primary[arm][j] - val.losses(d - shift, beta))
            else:
                prob = expit(beta * (d[val.ib] - d[val.ia]))
                kiai["predicted"][arm].append(oriented_mean(prob))
            if arm == "full":
                row = json.loads((folder / "result.json").read_text())
                path = folder / "final.pt"
                if base.digest(path) != row["checkpoint_sha256"]:
                    raise ValueError(f"Wrong checkpoint {path}")
                model = exp.cnn_input.InputCNN(arm, seed).eval()
                model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
                diff = model(off, torch.zeros(1), p, n) - model(x, torch.zeros(1), p, n)
                kiai["cpu_fp32_off_minus_on"].append(diff.item())
    direct = np.asarray(direct)
    positive = (od[val.ia] > 0) & (od[val.ib] > 0)
    od_head = dict(on_minus_off=stats(val, direct, np.ones_like(positive)),
                   excluding_od_zero=stats(val, direct, positive))
    return dict(split="val", seeds=list(seeds), sv_max_pulses_lower_bound=sv,
                sv_sensitivity=cutoffs, kiai=kiai, od_head=od_head)


if __name__ == "__main__":
    result = diagnose()
    base.dump(exp.OUTPUT / "diagnostics.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))
