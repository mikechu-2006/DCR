"""Hold CNN weights fixed and vary only the input OD on P4 validation charts."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_rf_train as rf, cnn_dan_train as dan  # noqa: E402

OUTPUT = rf.OUTPUT / "od_intervention"


def load(arm, seed, cfg):
    if arm == "S":
        folder = rf.OUTPUT / str(seed) / "S" / "warm"
        model = rf.ReceptiveCNN("S", seed)
    else:
        folder = dan.OUTPUT / "p2" / str(seed) / "od_input"
        model = dan.DanCNN(2, "od_input", seed)
    info = json.loads((folder / "result.json").read_text())
    trained = json.loads((folder / "config.json").read_text())
    if (trained["arm"], trained["seed"], trained["power"], trained["scale"]) != (arm, seed, 2, .4):
        raise ValueError("Mismatched checkpoint")
    if any(trained[k] != cfg[k] for k in ("split_sha256", "cache_sha256", "scaler", "od_sha256", "max_frames")):
        raise ValueError("Unexpected data")
    state, _ = rf.load_checkpoint(folder, trained)
    model.load_state_dict(state)
    old = pd.read_csv(folder / "val_scores.csv", float_precision="round_trip").set_index("beatmap_id")
    return model.cuda().eval(), old.score, info


@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    cache, val, target, _, _, cfg = rf.prepare(0, torch.device("cuda"))
    models = {(a, s): load(a, s, cfg) for a in ("S", "od_input") for s in range(3)}
    estimates = {key: {} for key in models}
    for group in rf.train.groups(val.ids, cache.frames, cfg["max_frames"]):
        x, od, p, lengths = [v.cuda() for v in cache.batch(group)]
        values = (od, torch.zeros_like(od), -torch.ones_like(od), torch.ones_like(od))
        for key, (model, _, _) in models.items():
            inputs = x if key[0] == "S" else x[:, :19].contiguous()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = torch.stack([model(inputs, z, p, lengths) for z in values], dim=1)
            estimates[key].update(zip(group, scores.cpu().tolist(), strict=True))
    results = {}
    for (arm, seed), (_, baseline, row) in models.items():
        table = pd.DataFrame.from_dict(estimates[arm, seed], orient="index",
                                       columns=["real", "zero", "minus", "plus"]).loc[val.ids]
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError("Nonfinite scores")
        diff = np.abs(baseline.loc[val.ids] - table.real)
        save = OUTPUT / f"{arm}_{seed}.csv"
        rf.train.save_file(save, lambda f: table.to_csv(f, index_label="beatmap_id"))
        slope = (table.plus - table.minus)/2
        result = dict(checkpoint_sha256=row["checkpoint_sha256"], table_sha256=rf.train.digest(save),
                      original_max_change=float(diff.max()), slope_mean=float(slope.mean()),
                      slope_sd=float(slope.std()), positive_fraction=float((slope > 0).mean()))
        for name, ds in (("dan", target), ("validation", val)):
            beta = row[name]["beta"]
            actual = ds.evaluate(table.real.to_dict(), beta=beta)
            zero = ds.evaluate(table.zero.to_dict(), beta=beta)
            result[name] = dict(actual=actual, zero=zero, direct_effect=actual["nll"] - zero["nll"],
                                replay_nll_diff=actual["nll"]-row[name]["nll"])
        print(arm, seed, result["original_max_change"], result["dan"], flush=True)
        results[f"{arm}_{seed}"] = result
    rf.train.dump(OUTPUT / "summary.json", dict(split="val", controls="standardized OD 0, -1 and +1",
                                               scaler=cfg["scaler"], results=results))


if __name__ == "__main__":
    main()
