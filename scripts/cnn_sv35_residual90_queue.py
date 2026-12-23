"""Queue three seeds per arm on idle devices 0-2 only."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_queue as q

ROOT = q.BASE / "gap_order/residual90"
LOG = ROOT / "logs"
TRAIN = q.ROOT / "scripts/cnn_sv35_residual90_train.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("machine", choices=["84", "27"])
    host = parser.parse_args().machine
    arms = ("Confidence",) if host == "27" else ("Base", "Residual")
    if host == "27":
        assert all("3090" in q.query(str(i), "gpu", "name") for i in range(3))
    else:
        assert q.query("3", "gpu", "uuid") == q.RESERVED
    os.umask(0o077)
    LOG.mkdir(parents=True, exist_ok=True)
    lock = (LOG / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu = [q.query(str(i), "gpu", "uuid") for i in range(3)]
    assert len(set(gpu)) == 3 and q.RESERVED not in gpu
    pending = [(arm, str(seed)) for arm in arms for seed in range(3)]
    pending = [
        item
        for item in pending
        if not (ROOT / item[0] / "to90" / item[1] / "result.json").exists()
    ]
    running = {}
    failed = []
    while pending or running:
        for uid, (proc, item) in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            q.report("end", *item, code, uid)
            if code or not (ROOT / item[0] / "to90" / item[1] / "result.json").exists():
                failed.append(item)
            del running[uid]
        for uid in gpu:
            if not pending:
                break
            if uid in running:
                continue
            try:
                if not q.idle(uid) or int(q.query(uid, "gpu", "utilization.gpu")) > 25:
                    continue
            except (subprocess.CalledProcessError, ValueError):
                continue
            arm, seed = item = pending.pop(0)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=uid,
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                PYTHONNOUSERSITE="1",
            )
            with (LOG / f"{arm}{seed}.log").open("a") as out:
                p = subprocess.Popen(
                    ["nice", "-n", "10", sys.executable, "-Bu", str(TRAIN), arm, seed],
                    cwd=q.ROOT,
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            q.report("start", arm, seed, uid, p.pid)
            running[uid] = p, item
        if pending or running:
            time.sleep(30)
    q.report("done", failed)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
