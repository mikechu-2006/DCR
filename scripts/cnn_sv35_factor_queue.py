"""Run Factor50 on available A4500s. No evaluation labels on the training host."""

import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/cnn_p4_sv35"
OUT = BASE / "factor50"
LOG = OUT / "logs"
TRAIN = ROOT / "scripts/cnn_sv35_factor_train.py"
RESERVED = "GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5"
LINKS = ("sat", "floor", "bt")
PARENTS = {"A": "pool30/A/A", "B": "period/C/A", "C": "factor50/C30/A", "D": "lambda30/L1/A"}


def report(*args):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *args, flush=True)


def query(device, what, fields):
    return subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-" + what + "=" + fields,
         "--format=csv,noheader,nounits"], text=True
    ).strip()


def idle(uuid):
    for line in query(uuid, "compute-apps", "pid,process_name,used_gpu_memory").splitlines():
        pid, process, mem = line.split(", ")
        if process != "/usr/bin/sunshine" or not mem.isdigit() or int(mem) >= 300:
            return False
    return int(query(uuid, "gpu", "memory.free")) >= 12000


def jobs(seeds):
    # Front-load the extra parents. As soon as one is verified its C branches are eligible.
    for seed in seeds:
        yield "C30", seed, ""
    for arm in "DABC":
        for link in LINKS:
            for seed in seeds:
                yield arm, seed, link


def directory(job):
    arm, seed, link = job
    if arm == "C30":
        return OUT / arm / "A" / str(seed) / "joint"
    return OUT / arm / link / str(seed)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(job):
    arm, seed, link = job
    path = directory(job)
    data = json.loads((path / "result.json").read_text())
    cfg = data["config"]
    expected = dict(factor_arm=arm, seed=seed, objective=link or "bt", ln_half=True,
                    sigma_ms=0, arm="H60", target=50 if link else 30, scale=0.4,
                    stage="extension" if link else "joint")
    if not expected.items() <= cfg.items() or json.loads((path / "config.json").read_text()) != cfg:
        raise ValueError(f"Bad config {path}")
    for name in ("final.pt", "val_scores.csv"):
        if digest(path / name) != data["files"][name]:
            raise ValueError(f"Bad hash {path/name}")
    with (path / "val_scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if (len(rows) != 2053 or len({r["beatmap_id"] for r in rows}) != 2053 or
            not all(math.isfinite(float(r["score"])) and abs(float(r["u"])) <= 0.700001
                    for r in rows)):
        raise ValueError(f"Bad validation predictions {path}")
    if link:
        parent = BASE / PARENTS[arm] / str(seed) / "joint"
        log_beta, shape = data["link"]
        if not (0.04999 <= math.exp(log_beta) <= 5.00001 and
                0 <= shape <= dict(bt=0, floor=.25, sat=1)[link] and
                cfg["parent"] == digest(parent / "final.pt") and
                any(float(r["u"]) != 0 for r in rows)):
            raise ValueError(f"Invalid parent, link or readout {path}")
    return data


def audit(seeds):
    summary = {}
    for seed in seeds:
        for arm in "ABCD":
            basis = None
            for link in LINKS:
                row = verify((arm, seed, link))
                cfg = row["config"]
                same = {k: cfg[k] for k in (
                    "parent", "initial", "schedule", "steps", "offset", "total_views",
                    "train_rows", "period_rule", "sampling_arm", "random_mirror", "jitter"
                )}
                if basis is not None and basis != same:
                    raise ValueError(f"Unmatched forks {arm} {seed}")
                basis = same
                summary[f"{arm}.{link}.{seed}"] = dict(
                    **same, link=row["link"], files=row["files"], seconds=row["seconds"])
    name = "seed1" if seeds == (1,) else "all"
    tmp = LOG / (name + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(LOG / (name + ".verified.json"))
    report("verified", name, len(summary), "branches")


def launch(job, uuid):
    arm, seed, link = job
    folder = directory(job)
    if not link:
        folder = folder.parent
    folder.mkdir(parents=True, exist_ok=True)
    cmd = ["nice", "-n", "5", sys.executable, "-Bu", str(TRAIN), arm, str(seed)]
    if link:
        cmd.append(link)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONNOUSERSITE="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with (folder / "train.log").open("a") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    report("started", job, uuid, "pid", child.pid)
    return child


def run(seeds, devices):
    pending, active, checked = [], {}, set()
    for job in jobs(seeds):
        if (directory(job) / "result.json").exists():
            verify(job)
            checked.add(job)
        else:
            pending.append(job)
    report("stage", seeds, "verified", len(checked), "pending", len(pending))
    failed = []
    while pending or active:
        for uuid, (job, proc) in list(active.items()):
            if proc.poll() is None:
                continue
            del active[uuid]
            try:
                if proc.returncode:
                    raise RuntimeError(f"exit {proc.returncode}")
                result = verify(job)
                checked.add(job)
                report("finished", job, uuid, "parameters", result["link"])
            except Exception as error:
                report("failed", job, repr(error))
                failed.append(job)
        if failed:
            if not active:
                raise RuntimeError(f"Inspect train.log and restart after correcting {failed}")
        else:
            for uuid in devices:
                if uuid in active:
                    continue
                job = next((j for j in pending if j[0] != "C" or
                            ("C30", j[1], "") in checked), None)
                if job is None:
                    break
                try:
                    ready = idle(uuid)
                except (subprocess.CalledProcessError, ValueError) as exc:
                    report("device status unavailable", uuid, repr(exc))
                    continue
                if ready:
                    active[uuid] = job, launch(job, uuid)
                    pending.remove(job)
        if active or pending:
            time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(ROOT)
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = [query(str(i), "gpu", "uuid") for i in args.devices]
        if (len(set(devices)) != len(devices) or RESERVED in devices or
                any(not uuid.startswith("GPU-") for uuid in devices)):
            raise RuntimeError("Device list rejected")
        for uuid in devices:
            report(uuid, "idle", idle(uuid))
        subprocess.run(["sha256sum", "--quiet", "-c", str(OUT / "parents.sha256")], check=True)
        subprocess.run(["sha256sum", "--quiet", "-c", str(OUT / "inputs.sha256")], check=True)
        if args.check:
            return
        run((1,), devices)
        audit((1,))
        run((0, 2), devices)
        audit((0, 1, 2))


if __name__ == "__main__":
    main()
