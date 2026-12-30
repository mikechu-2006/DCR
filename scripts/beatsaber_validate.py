"""Score available Beat Saber checkpoints locally on the frozen validation pairs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_pairs import load_pairs


def check_checkpoint(path, data, val, config):
    """Run an engineering check on a saved worker checkpoint without changing training."""
    import torch
    from scripts.beatsaber_pilot import BeatSaberH60, Charts

    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["config"] != config:
        raise ValueError("Mismatched checkpoint")
    net = BeatSaberH60()
    net.load_state_dict(state["model"])
    net.eval()
    charts = Charts(data / "worker/charts.npz", torch.device("cpu"))
    with np.load(data / "worker/draws.npz") as plan:
        ids = np.arange(int(plan["n_train"]), len(charts.length))
    if len(ids) != len(val.boards):
        raise ValueError("Wrong validation input count")
    seen = state["seen"]
    with torch.no_grad():
        predictions = []
        for start in range(0, len(ids), 24):
            batch = ids[start : start + 24]
            predictions.append(
                charts.predict(
                    net, batch, seen > config["add_scale_after"], 50000
                ).numpy()
            )
            print("check", seen, "validation charts", start + len(batch), flush=True)
    d, u = np.concatenate(predictions).T
    metrics = val.evaluate(d, u)
    metrics.update(
        seen=seen, checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    np.savez(path.with_suffix(".npz"), d=d, u=u)
    path.with_suffix(".json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    return metrics


def evaluate(folder, data, check=None):
    summary = json.loads((data / "summary.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    if (
        config["inputs"] != summary["worker_sha256"]
        or config["seed"] != summary["seed_model"]
        or config["draws"] != summary["draws"]
        or config["model"] != "H60"
        or config["threshold"] != 0.4
        or hashlib.sha256((data / "val.npz").read_bytes()).hexdigest()
        != summary["val_sha256"]
    ):
        raise ValueError("Run does not match frozen pilot")
    for name, expected in config["inputs"].items():
        if (
            hashlib.sha256((data / "worker" / name).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError("Worker inputs changed")
    for name, expected in config["sources"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Training source changed: {name}")
    val = load_pairs(data, "val")
    if len(val.boards) != summary["val"]["boards"]:
        raise ValueError("Unexpected validation chart set")
    if check is not None:
        return check_checkpoint(check, data, val, config)
    output = {
        "validation": summary["val"],
        "references": summary["validation_references"],
        "H60": {},
    }
    for step in sorted(
        {
            min(2000, config["add_scale_after"]),
            config["add_scale_after"],
            config["draws"],
        }
    ):
        path = folder / f"val_{step}.npz"
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as f:
            d, u = f["d"], f["u"]
        if (np.abs(u) > 0.70001).any() or (
            step <= config["add_scale_after"] and np.any(u)
        ):
            raise ValueError(f"Invalid scale head at {step}")
        res = val.evaluate(d, u)
        if (
            res["pairs"] != summary["val"]["pairs"]
            or res["oof_weight_share"] < 0.999999
        ):
            raise ValueError("Incomplete evaluation")
        res["prediction_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        output["H60"][str(step)] = res
    target = folder / "validation.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    tmp.replace(target)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs/beatsaber/seed0/run"))
    p.add_argument("--data", type=Path, default=Path("data/processed/beatsaber/pilot"))
    p.add_argument(
        "--check", type=Path, help="Separate local diagnostic for a saved .pt file"
    )
    args = p.parse_args()
    print(json.dumps(evaluate(args.folder, args.data, args.check), indent=2))
