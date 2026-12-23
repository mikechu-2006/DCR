"""Use the same seed-to-host assignment and device locks as Size50."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front_train as run, cnn_sv35_size_queue as queue

ROOT=run.ROOT
LOG=ROOT/'logs'
SCRIPT=Path(run.__file__).resolve()
original_check=queue.check


def check(name,seed):
    with patch.multiple(queue,JOBS=run.JOBS,ROOT=ROOT,DIMS=run.DIMS,SCRIPT=SCRIPT):
        proof=original_check(name,seed)
    if proof:
        for stage in (f'A/{seed}/warm',f'A/{seed}/joint',f'bt/{seed}'):
            cfg=run.size.job.read(ROOT/name/stage/'config.json')
            assert cfg['pre_dilations']==list(run.front.DILATIONS[name[2:]])
            assert cfg['attention_radius']==1371 and cfg['post']==0
            assert cfg['size_sources'][SCRIPT.name]==queue.q.digest(SCRIPT)
            assert cfg['size_sources']['cnn_sv35_front.py']==queue.q.digest(Path(run.front.__file__))
    return proof


if __name__=='__main__':
    os.umask(0o077)
    os.chdir(queue.q.ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument('shard',choices=('main','second'))
    args=parser.parse_args()
    LOG.mkdir(parents=True,exist_ok=True)
    with (LOG/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with patch.multiple(queue,ROOT=ROOT,JOBS=run.JOBS,LOG=LOG,SCRIPT=SCRIPT,check=check):
            queue.run(args.shard)
