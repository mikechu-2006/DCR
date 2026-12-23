"""Finish the three queued Front50 seed-0 jobs on the 3090 host."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front_queue as front

q = front.queue.q
LOG = front.LOG
ASSIGNMENTS = {'H-S8': 2, 'H-D16': 3, 'H-S16': 0}


def worker(arm):
    index = str(ASSIGNMENTS[arm])
    uuid = q.query(index, 'gpu', 'uuid')
    assert q.query(index, 'gpu', 'name') == 'NVIDIA GeForce RTX 3090'
    assert uuid != q.RESERVED and uuid.startswith('GPU-')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONNOUSERSITE='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (q.BASE / 'backbone/logs' / (uuid + '.lock')).open('a') as lock:
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if q.idle(uuid) and int(q.query(uuid, 'gpu', 'utilization.gpu')) <= 20:
                break
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(30)
        with (LOG / f'{arm}.0.log').open('a') as out:
            q.report('started', arm, 0, index, uuid)
            subprocess.run(['nice', '-n', '5', sys.executable, '-Bu', str(front.SCRIPT), arm, '0'],
                           env=env, stdout=out, stderr=subprocess.STDOUT,
                           pass_fds=(lock.fileno(),), check=True)
        q.report('finished', arm, 0, index, uuid)


def main():
    os.umask(0o077)
    os.chdir(q.ROOT)
    with (LOG / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert len(set(ASSIGNMENTS.values())) == len(ASSIGNMENTS)
        previous = LOG / 'second.verified.json'
        done = {f'{a}/2': front.check(a, 2) for a in front.run.JOBS}
        assert all(done.values()) and done.items() <= json.loads(previous.read_text()).items()
        pending = [a for a in ASSIGNMENTS if not front.check(a, 0)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(worker, pending))
        # The shared verifier patches module globals, so invoke it serially.
        for arm in ASSIGNMENTS:
            done[f'{arm}/0'] = front.check(arm, 0)
        assert len(done) == 7 and all(done.values())
        tmp = previous.with_suffix('.tmp')
        tmp.write_text(json.dumps(done, indent=2))
        tmp.replace(previous)
        q.report('verified', list(done))


if __name__ == '__main__':
    main()
