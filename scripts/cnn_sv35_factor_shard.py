"""Run disjoint seeds on two hosts, keeping all paired branches together."""

import argparse
import fcntl
import os
import subprocess
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_queue as q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", choices=("main", "second"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(q.ROOT)
    main = args.shard == "main"
    nums = (0, 1, 2) if main else (1, 2)
    seeds = (1, 0) if main else (2,)
    devices = [q.query(str(i), "gpu", "uuid") for i in nums]
    if (len(set(devices)) != len(devices) or q.RESERVED in devices or
            any(not uuid.startswith("GPU-") for uuid in devices)):
        raise RuntimeError("Device list rejected")
    for uuid in devices:
        q.report(uuid, "idle", q.idle(uuid))
    for label in ("parents", "inputs"):
        name = label + ("" if main else "2") + ".sha256"
        subprocess.run(["sha256sum", "--quiet", "-c", str(q.OUT / name)], check=True)
    if args.check:
        return
    with (q.LOG / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        q.report("assigned", seeds, "GPUs", nums)
        for seed in seeds:
            q.run((seed,), devices)
            if seed == 1:
                q.audit((1,))
        q.audit(seeds)
        (q.LOG / "all.verified.json").replace(q.LOG / "host.verified.json")
        q.report("completed", seeds)


if __name__ == "__main__":
    main()
