"""Re-evaluate archived Performance A square 0.4 scores on both P4 validation sets."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_history_data as data, cnn_history_train as train  # noqa: E402
from dcr.cnn_dan import SCALES, TARGET  # noqa: E402
from dcr.cnn_dan_eval import target_set  # noqa: E402
from dcr.cnn_history_eval import development_rows, validation_set  # noqa: E402

OUTPUT = data.RUN_DIR / "dan04_reference"


def evaluate(seed, val, dan):
    src = data.RUN_DIR / "performance" / str(seed) / "A"
    info = json.loads((src / "result.json").read_text())
    cfg = info["config"]
    if (info["checkpoint_sha256"] != train.digest(src / "final.pt")
            or info["val_scores_sha256"] != train.digest(src / "val_scores.csv")
            or cfg["cache_sha256"] != train.digest(data.CACHE_DIR / "index.json")
            or cfg["split_sha256"] != train.digest(data.SPLIT)
            or cfg["schedule_sha256"] != data.PLAN_DIGESTS[seed]
            or (cfg["arm"], cfg["seed"], cfg["objective"], cfg["power"], cfg["bt_scale"], cfg["s"])
            != ("A", seed, "bt", 2, SCALES[2], None)):
        raise ValueError("Invalid Performance A checkpoint or training configuration")
    frame = pd.read_csv(src / "val_scores.csv", float_precision="round_trip").set_index(
        "beatmap_id", verify_integrity=True)
    if info["metrics"]["primary"] != "bt04" or not np.array_equal(frame.score, frame.bt04):
        raise ValueError("Expected the archived 0.4 score")
    scores = frame.score.to_dict()
    metrics = val.evaluate(scores)
    if not np.isclose(metrics["nll"], info["metrics"]["nll"], rtol=0, atol=1e-9):
        raise ValueError("Could not reproduce the archived full validation NLL")
    return dict(seed=seed, checkpoint_sha256=info["checkpoint_sha256"],
                scores_sha256=info["val_scores_sha256"], dan=dan.evaluate(scores), validation=metrics)


def main():
    val = validation_set(development_rows())
    dan = target_set(val, TARGET)
    results = [evaluate(seed, val, dan) for seed in range(3)]
    means = {name: {metric: float(np.mean([row[name][metric] for row in results]))
                    for metric in ("nll", "acc_record")} for name in ("dan", "validation")}
    OUTPUT.mkdir(exist_ok=True, parents=True)
    train.dump(OUTPUT / "reference.json", dict(source="performance/A", split="val", target=TARGET,
               power=2, scale=SCALES[2], coverage=dan.coverage, by_seed=results, means=means))
    for row in results:
        print(row["seed"], row["dan"], row["validation"])
    print(means)


if __name__ == "__main__":
    main()
