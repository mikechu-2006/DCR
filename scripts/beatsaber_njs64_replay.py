"""Replay frozen narrow H60 checkpoints on the baseline's 512 training charts.

Runs on the anonymous worker in CPU FP32 after all GPU locks are released.
No changes to training or validation and no leaderboard inputs are needed.
"""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.beatsaber_njs64_train import (
    MODEL,
    ROOT,
    SOURCES,
    BeatSaberNJS64,
    NJSCharts,
    atomic,
    digest,
    verify,
)


def check(prediction, ids, sha):
    with np.load(prediction) as z:
        if (
            str(z["sha"]) != sha
            or not np.array_equal(z["ids"], ids)
            or any(
                z[k].shape != ids.shape or not np.isfinite(z[k]).all()
                for k in ("d", "u")
            )
            or not 0 < float(z["beta"]) <= 5.00001
        ):
            raise ValueError(f"Invalid replay file {prediction}")


@torch.inference_mode()
def replay():
    worker, run = Path("worker"), Path("run")
    meta = verify(worker)
    n = meta["n_train"]
    if n != 2470 or meta["seeds"] != [0, 1, 2] or meta["pairs"] != 300000:
        raise ValueError("Expected frozen Beat Saber plan")
    signature = {k: digest(ROOT / k) for k in SOURCES}
    ids = np.random.default_rng(20261228).choice(n, 512, replace=False)
    charts = NJSCharts(worker, torch.device("cpu"), n)
    model = BeatSaberNJS64().eval()
    out = run / "replay"
    out.mkdir(exist_ok=True)
    for seed in meta["seeds"]:
        parent = run / f"seed{seed}"
        hashes = {
            entry["seen"]: entry["sha256"]
            for entry in map(
                json.loads, (parent / "metrics.jsonl").read_text().splitlines()
            )
            if entry["event"] == "saved"
        }
        for t in (300000, 200000):
            file = parent / f"state_{t}.pt"
            sha = digest(file)
            if sha != hashes[t]:
                raise ValueError(f"Corrupt checkpoint {file}")
            dest = out / f"seed{seed}_{t}.npz"
            if not dest.exists():
                state = torch.load(file, map_location="cpu", weights_only=True)
                cfg = state["config"]
                if (
                    state["seen"] != t
                    or cfg["seed"] != seed
                    or cfg["model"] != MODEL
                    or cfg["sources"] != signature
                    or cfg["manifest_sha256"] != digest(worker / "manifest.json")
                ):
                    raise ValueError(f"Wrong snapshot {file}")
                model.load_state_dict(state["model"])
                rows = []
                for chunk in np.array_split(ids, 8):
                    if Path("pause").exists():
                        print("replay paused")
                        return
                    rows.append(charts.predict(model, chunk, True, 45000).numpy())
                d, u = np.concatenate(rows).T
                beta = state["log_beta"].exp().item()
                atomic(
                    dest, lambda f: np.savez(f, ids=ids, d=d, u=u, beta=beta, sha=sha)
                )
            check(dest, ids, sha)
            print("verified", dest, flush=True)
    print("replay complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    replay()
