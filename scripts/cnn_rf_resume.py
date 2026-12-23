"""Resume specified hybrid RF array indices on otherwise idle GPUs outside Slurm."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/cnn_p4/rf15"
ARMS = ("H16", "R16", "H60", "R60")


def task(index):
    if not 12 <= index <= 23:
        raise ValueError("Only the hybrid part of the array is supported")
    return ARMS[index // 3 - 4], index % 3


def gpu_info(index):
    data = subprocess.check_output([
        "nvidia-smi", "-i", str(index), "--format=csv,noheader,nounits",
        "--query-gpu=uuid,memory.used,utilization.gpu",
    ], text=True)
    uuid, memory, utilization = data.strip().split(",")
    return uuid.strip(), int(memory), int(utilization)


def check_start(gpu, uuid, seeds, logs):
    """Verify transfer before training. Leave the archived config and loss untouched."""
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    sys.path.insert(0, str(ROOT))
    import torch
    from scripts import cnn_rf_train as rf, cnn_rf_transfer as transfer

    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 required")
    check = dict(gpu=gpu, uuid=uuid, **transfer.runtime(), starts={})
    for seed in seeds:
        ctx = transfer.prepare(seed, device)
        cache, _, _, plan, _, _ = ctx
        warm, cfg = rf.initialize(ctx, "S", "warm")
        state, row = rf.load_checkpoint(OUTPUT / str(seed) / "S" / "warm", cfg)
        warm.load_state_dict(state)
        warm.to(device)
        before = row["probes"][-1]
        probe, digest = transfer.measured_probe(warm, cache, plan, device, before["step"], before["views"])
        delta = probe["loss"] - before["loss"]
        print(seed, "S probe", probe, "minus source", delta, flush=True)
        with torch.no_grad():
            ids = plan[cfg["steps"]][0]
            scores = rf.train.forward(warm.eval(), cache, ids, device)
            starts = set()
            for arm in ARMS:
                model, params = rf.initialize(ctx, arm, "joint")
                starts.add(params["attn_init_sha256"])
                out = rf.train.forward(model.to(device).eval(), cache, ids, device)
                torch.testing.assert_close(out, scores, atol=0., rtol=0.)
        if len(starts) != 1:
            raise ValueError(f"Unpaired attention initialization for seed {seed}")
        check["starts"][seed] = dict(source=before, local=probe, drift=delta, score_sha256=digest, attention=starts.pop(),
                                     checkpoint=row["checkpoint_sha256"])
        rf.train.dump(logs / f"preflight_{gpu}.json", check)


def run(index, gpu, uuid, logs):
    arm, seed = task(index)
    folder = OUTPUT / str(seed) / arm
    log = logs / f"{index}_{arm}_{seed}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    args = ["--seed", str(seed), "--arm", arm]
    with log.open("a") as stream:
        for script, extra in (("train", ["--stage", "joint"]), ("diagnostics", [])):
            if script == "diagnostics" and (folder / "diagnostics.json").is_file():
                diag = json.loads((folder / "diagnostics.json").read_text())
                row = json.loads((folder / "result.json").read_text())
                if (diag["arm"], diag["seed"], diag["checkpoint_sha256"]) != (arm, seed, row["checkpoint_sha256"]):
                    raise ValueError("Unmatched existing diagnostics")
                continue
            cmd = [sys.executable, "-B", "-u", "scripts/cnn_rf_transfer.py", script, *args, *extra]
            print(datetime.now().isoformat(), gpu, uuid, *cmd, file=stream, flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not (folder / "diagnostics.json").is_file():
        raise RuntimeError(f"Missing diagnostics for {index}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--check-only", action="store_true", help="Verify warm starts and inserted blocks")
    parser.add_argument("indices", nargs="+", type=int, choices=range(12, 24))
    args = parser.parse_args()
    if len(set(args.indices)) != len(args.indices):
        parser.error("Duplicate array task")
    os.umask(0o077)
    logs = OUTPUT / "resume_logs"
    logs.mkdir(parents=True, exist_ok=True)
    uuid = gpu_info(args.gpu)[0]
    with (logs / (uuid + ".lock")).open("a") as gpu_lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.check_only:
            if gpu_info(args.gpu)[1] > 1024:
                raise RuntimeError("Chosen GPU already occupied")
            check_start(args.gpu, uuid, sorted({task(i)[1] for i in args.indices}), logs)
            return
        pending = list(args.indices)
        while pending:
            index = pending[0]
            if (logs / f"{index}.done").exists():
                pending.pop(0)
                continue
            current, mem, util = gpu_info(args.gpu)
            if current != uuid:
                raise RuntimeError("GPU numbering changed")
            if mem > 1024 or util > 10:
                print(datetime.now().isoformat(), "waiting for idle GPU", args.gpu, mem, util, flush=True)
                time.sleep(30)
                continue
            pending.pop(0)
            with (logs / f"{index}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if (logs / f"{index}.done").exists():
                    continue
                print(datetime.now().isoformat(), "start", index, task(index), flush=True)
                run(index, args.gpu, uuid, logs)
                (logs / f"{index}.done").write_text(datetime.now().isoformat() + "\n")
                print(datetime.now().isoformat(), "complete", index, flush=True)
        print(datetime.now().isoformat(), "pass finished", flush=True)


if __name__ == "__main__":
    main()
