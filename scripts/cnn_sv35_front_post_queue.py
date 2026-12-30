"""Queue the second S24 batch: duplicated post halves and dual-scale controls."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import (
    cnn_sv35_front as front,
    cnn_sv35_front_candidates as candidates,
    cnn_sv35_front_post as post_module,
    cnn_sv35_front_post_train as run,
    cnn_sv35_s24_train as s24,
)
from scripts.cnn_sv35_factor_queue import (
    BASE, ROOT as REPO, RESERVED, digest, idle, query, report,
)

ROOT = run.ROOT
LOG = ROOT / 'logs'
JOBS = run.STRUCTURES
SCRIPT = Path(run.__file__).resolve()
LAUNCH = Path(__file__).resolve().with_name('cnn_sv35_front_post_launch.py')
POST = Path(post_module.__file__).resolve()
CANDIDATES = Path(candidates.__file__).resolve()
FRONT = Path(front.__file__).resolve()
S24_TRAIN = Path(s24.__file__).resolve()
TAIL = run.TAIL


def check(name, seed):
    assert name in JOBS
    spec = run.SPECS[name]
    arch = dict(
        structure=name, pre_dilations=list(spec['pre']),
        post_dilations=list(spec['post']), near_dilation=spec['near'],
        front_radius_ms=60 + 20 * sum(spec['pre']), attention_radius=1371,
        arch_sources={
            SCRIPT.name: digest(SCRIPT), POST.name: digest(POST),
            CANDIDATES.name: digest(CANDIDATES), FRONT.name: digest(FRONT),
        },
    )
    meta = json.loads((ROOT / 'plans/plans.json').read_text())
    entry = meta['plans'][str(seed)]
    tail_meta = json.loads((TAIL / 'plans.json').read_text())
    tailref = tail_meta['plans'][str(seed)]
    common = dict(arch, period_rule='C', sampling_arm='L1', objective='bt',
                  warmup='S24', s24_source=digest(S24_TRAIN),
                  s24_manifest=digest(ROOT / 'plans/plans.json'),
                  ln_half=True, sigma_ms=0, scale=.4)
    stages = [
        (10, ROOT / name / 'D/A' / str(seed) / 'warm',
         dict(common, stage='warm', target=10, plan=entry['digest'],
              schedule=entry['prefix']['digest'], total_views=entry['views'][0],
              steps=entry['steps'][0], offset=0), False),
        (30, ROOT / name / 'D/A' / str(seed) / 'joint',
         dict(common, stage='joint', target=30, plan=entry['joint'],
              schedule=entry['prefix']['digest'], total_views=entry['prefix']['views'][1],
              steps=entry['prefix']['steps'][1] - entry['prefix']['steps'][0],
              offset=entry['steps'][0]), False),
        (50, ROOT / name / 'D/bt' / str(seed),
         dict(common, stage='extension', target=50, plan=entry['extension'],
              schedule=entry['extension'], total_views=entry['total'],
              steps=entry['steps50'] - entry['prefix']['steps'][1],
              offset=entry['prefix']['steps'][1]), True),
        (90, ROOT / name / 'to90' / str(seed),
         dict(common, stage='budget', target=90, plan=tailref['digest'],
              schedule=tailref['digest'], total_views=tailref['total'],
              steps=7042, offset=tailref['offset'],
              parent_schedule=entry['through'],
              to90_source=digest(SCRIPT),
              to90_manifest=digest(TAIL / 'plans.json')), True),
    ]
    parent = None
    result = {}
    for target, folder, expected, has_u in stages:
        if not (folder / 'result.json').exists():
            return None
        row = json.loads((folder / 'result.json').read_text())
        cfg = row['config']
        assert expected.items() <= cfg.items(), (name, seed, target)
        assert cfg == json.loads((folder / 'config.json').read_text())
        assert cfg.get('parent') == parent
        for key in ('final.pt', 'val_scores.csv'):
            assert digest(folder / key) == row['files'][key]
        parent = row['files']['final.pt']
        result[str(target)] = parent
        with (folder / 'val_scores.csv').open() as handle:
            scores = list(csv.DictReader(handle))
        assert len({r['beatmap_id'] for r in scores}) == len(scores) == 2053
        assert all(math.isfinite(float(r['score'])) and abs(float(r['u'])) <= .700001
                   for r in scores)
        if has_u:
            assert any(float(r['u']) for r in scores)
    if cfg['parameters'] <= 0 or parent is None:
        return None
    return result


def worker(index, seeds):
    uuid = query(str(index), 'gpu', 'uuid')
    assert uuid.startswith('GPU-') and uuid != RESERVED
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONNOUSERSITE='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    lock_path = BASE / 'backbone/logs' / (uuid + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        for seed in seeds:
            for name in JOBS:
                if check(name, seed):
                    report('verified existing', name, seed, index, uuid)
                    continue
                while True:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if idle(uuid) and int(query(uuid, 'gpu', 'utilization.gpu')) <= 20:
                        break
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    time.sleep(30)
                with (LOG / f'{name}.{seed}.log').open('a') as out:
                    report('started', name, seed, index, uuid)
                    subprocess.run(
                        ['nice', '-n', '5', sys.executable, '-Bu', str(LAUNCH), name, str(seed)],
                        env=env, stdout=out, stderr=subprocess.STDOUT,
                        pass_fds=(lock.fileno(),), check=True,
                    )
                fcntl.flock(lock, fcntl.LOCK_UN)
                report('finished', name, seed, index, uuid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('machine', choices=('27', '84'))
    args = parser.parse_args()
    os.umask(0o077)
    os.chdir(REPO)
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / 'post_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assignments = ({0: (0,), 1: (1,), 2: (2,)} if args.machine == '27'
                       else {0: (0, 1, 2)})
        with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
            futures = [pool.submit(worker, index, seeds)
                       for index, seeds in assignments.items()]
            for future in futures:
                future.result()
        done = {f'{name}/{seed}': check(name, seed)
                for name in JOBS for seed in range(3)}
        assert all(done.values())
        (LOG / f'{args.machine}_post.verified.json').write_text(
            json.dumps(done, indent=2) + '\n')
        report('verified post', args.machine, len(done))


if __name__ == '__main__':
    main()
