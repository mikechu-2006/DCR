"""Score the same 512 training charts as the baseline at zero phase, in CPU FP32."""

import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr.beatsaber_njs192 import BeatSaberNJS192
from scripts.beatsaber_njs192_train import MODEL, ROOT, SOURCES
from scripts.beatsaber_njs_train import NJSCharts, atomic, digest, verify

STEPS = (200000, 300000, 600000, 900000)


def check(d, u, beta, ids):
    if (
        any(x.shape != ids.shape or not np.isfinite(x).all() for x in (d, u))
        or np.any(np.abs(u) > 0.70001)
        or not 0 < beta <= 5.00001
    ):
        raise ValueError("Invalid chart predictions")


@torch.inference_mode()
def replay():
    worker, parent, out = Path("worker"), Path("run/seed0"), Path("run/replay")
    meta = verify(worker)
    n = meta["n_train"]
    if n != 2470 or meta["seeds"] != [0] or meta["pairs"] != 900000:
        raise ValueError("Expected the seed 0, 900k Beat Saber plan")
    manifest = digest(worker / "manifest.json")
    sources = {k: digest(ROOT / k) for k in SOURCES}
    hashes = {
        row["seen"]: row["sha256"]
        for row in map(json.loads, (parent / "metrics.jsonl").read_text().splitlines())
        if row["event"] == "saved"
    }
    ids = np.random.default_rng(20261228).choice(n, 512, replace=False)
    # Use the unshifted frozen raster, including unshifted 50 Hz event mass.
    charts = NJSCharts(worker, torch.device("cpu"), n)
    model = BeatSaberNJS192().eval()
    out.mkdir(exist_ok=True)
    for step in STEPS:
        file = parent / f"state_{step}.pt"
        sha = digest(file)
        if sha != hashes.get(step):
            raise ValueError(f"Unverified checkpoint {file}")
        state = torch.load(file, map_location="cpu", weights_only=True)
        cfg = state["config"]
        if (
            state["seen"] != step
            or cfg["seed"] != 0
            or cfg["model"] != MODEL
            or cfg["sources"] != sources
            or cfg["manifest_sha256"] != manifest
        ):
            raise ValueError(f"Unexpected snapshot {file}")
        beta = state["log_beta"].exp().item()
        dest = out / f"seed0_{step}.npz"
        if dest.exists():
            with np.load(dest, allow_pickle=False) as z:
                if (
                    str(z["sha"]) != sha
                    or float(z["beta"]) != beta
                    or not np.array_equal(z["ids"], ids)
                ):
                    raise ValueError(f"Unmatched replay {dest}")
                check(z["d"], z["u"], beta, ids)
        else:
            model.load_state_dict(state["model"])
            rows = []
            for chunk in np.array_split(ids, 8):
                if Path("pause").exists():
                    print("replay paused", flush=True)
                    return
                rows.append(charts.predict(model, chunk, True, 45000).numpy())
            d, u = np.concatenate(rows).T
            check(d, u, beta, ids)
            atomic(dest, lambda f: np.savez(f, ids=ids, d=d, u=u, beta=beta, sha=sha))
        print("verified", dest, flush=True)
    print("replay complete", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    replay()
