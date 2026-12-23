"""Re-score the frozen, Kiai-free 50 Hz P4 CNNs on validation without OD."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_input_train as exp  # noqa: E402
from scripts.cnn_history_coverage import roots  # noqa: E402

SCALES = (.025, .05, .075, .1, .125, .15, .175, .2, .225, .25, .275, .3,
          .35, .4, .5, .6, .8, 1.2, 1.6, 2.4, 3.2, 4.8, 8., 16.)
GRID = {f"p2_{a:g}": (2, a) for a in SCALES}
OUTPUT = exp.data.RUN_DIR / "threshold_no_kiai"


@torch.inference_mode()
def export(seed, device, out, max_frames, val, cache):
    folder = exp.OUTPUT / str(seed) / "no_kiai"
    row = json.loads((folder / "result.json").read_text())
    path = folder / "final.pt"
    weights = torch.load(path, weights_only=True, map_location="cpu")
    config = weights["config"]
    if (row["checkpoint_sha256"] != exp.train.digest(path)
            or row["val_scores_sha256"] != exp.train.digest(folder / "val_scores.csv")
            or any(row[k] != v for k, v in config.items())
            or (config["arm"], config["seed"], config["budget"]) != ("no_kiai", seed, 100000)
            or config["split_sha256"] != exp.train.digest(exp.data.SPLIT)
            or config["cache_sha256"] != exp.train.digest(exp.data.CACHE_DIR / "index.json")
            or config["model_sha256"] != exp.train.digest(exp.cnn_input.__file__)):
        raise ValueError(f"Wrong checkpoint, cache or input protocol in {folder}")
    model = exp.cnn_input.InputCNN("no_kiai", seed).eval()
    model.load_state_dict(weights["model"])
    if model.early or model.late or model.keep.flatten().tolist() != [1.]*19 + [0.]:
        raise ValueError("Need exactly the 19 note, timing and SV inputs")
    model.to(device)
    rows = {}
    start = time.monotonic()
    for i, ids in enumerate(exp.train.groups(val.ids, cache.frames, max_frames)):
        x, _, p, lengths = cache.batch(ids)
        if 20*((int(lengths.max())+19)//20) * len(ids) > max_frames and device.type == "cuda":
            raise ValueError("A complete chart exceeds the requested GPU frame limit")
        x[:, 19].zero_()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            score, details = model(x.to(device), torch.zeros(len(ids), device=device),
                                   p.to(device), lengths.to(device), return_details=True)
        for bid, r, w, ref in zip(ids, details["r"].cpu().numpy(), p.numpy(), score.cpu().tolist()):
            used = w > 0
            r, w = r[used].astype(np.float64), w[used].astype(np.float64)
            values = roots(r, w, grid=GRID)
            if abs(values["p2_0.1"] - ref) > 3e-5:
                raise ValueError(f"Root mismatch for chart {bid}")
            rows[bid] = dict(**values, mean=float(np.average(r, weights=w)))
        if i % 50 == 0 or len(rows) == len(val.ids):
            print(seed, len(rows), "charts", round(time.monotonic()-start, 2), "s", flush=True)
    frame = pd.DataFrame.from_dict(rows, orient="index").loc[val.ids]
    prev = pd.read_csv(folder/"val_scores.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True).loc[val.ids]
    refcheck = {}
    for name, key in (("p2_0.1", "score"), ("p2_0.2", "score_p02")):
        scores = val.evaluate(frame[name].to_dict())
        diff = (frame[name]-prev[key]).abs()
        refcheck[name] = dict(nll=scores["nll"], archived_nll=val.evaluate(prev[key].to_dict())["nll"],
                              median_abs_diff=float(diff.median()), max_abs_diff=float(diff.max()))
    dest = out / f"seed_{seed}.csv"
    exp.train.save_file(dest, lambda tmp: frame.to_csv(tmp, index_label="beatmap_id"))
    exp.train.dump(dest.with_suffix(".json"), dict(seed=seed, arm="no_kiai", training_scale=.1,
                   device=str(device), precision="bf16" if device.type == "cuda" else "fp32",
                   torch_version=str(torch.__version__), max_frames=max_frames,
                   checkpoint_sha256=row["checkpoint_sha256"], scores_sha256=exp.train.digest(dest),
                   reference=refcheck, split="val", coverage=val.coverage))
    print(seed, refcheck, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], choices=(0, 1, 2))
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--max-frames", type=int, default=64000)
    ap.add_argument("--run-dir", type=Path, default=OUTPUT)
    args = ap.parse_args()
    if args.max_frames <= 0 or len(set(args.seeds)) != len(args.seeds):
        ap.error("Expected positive frame limit and distinct seeds")
    val = exp.validation_set(exp.development_rows())
    cache = exp.data.ChartCache(exp.data.CACHE_DIR)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        export(seed, torch.device(args.device), args.run_dir, args.max_frames, val, cache)


if __name__ == "__main__":
    main()
