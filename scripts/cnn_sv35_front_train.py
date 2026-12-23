"""Train only the pre-attention variants of P0 on the matched Size50 plan."""
import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front as front, cnn_sv35_size_train as size

ROOT = size.ROOT.parent / 'front50'
JOBS = tuple('H-'+k for k in front.DILATIONS if k != 'P0')
DIMS = {key:(0,64,96) for key in front.DILATIONS}
base_context = size.prepare


def make(arm, seed, stats, *, name):
    return front.Front(arm, seed, stats, name=name.removeprefix('H-'))


def prepare(name, seed):
    if name not in JOBS:
        raise ValueError(name)
    early, late = base_context('H-P0',seed)
    seq = front.DILATIONS[name[2:]]
    for ctx in (early,late):
        cfg = ctx[-1]
        assert cfg['post']==0 and cfg['width']==96 and cfg['stem']==64
        cfg.update(size_arm=name,pre_dilations=list(seq),attention_radius=1371,
                   front_radius_ms=60+20*sum(seq))
        cfg['size_sources'].update({Path(k).name:size.train.digest(k)
                                    for k in (front.__file__,__file__)})
    return early,late


def run(name,seed,check=False):
    with patch.multiple(size,ROOT=ROOT,JOBS=JOBS,make=make,prepare=prepare):
        size.run(name,seed,check)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=JOBS)
    parser.add_argument('seed',type=int,choices=range(3))
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    if not args.check:
        uuid=os.environ['CUDA_VISIBLE_DEVICES']
        assert uuid.startswith('GPU-') and ',' not in uuid and uuid!='GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5'
        torch.cuda.set_per_process_memory_fraction(min(1.,12*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.name,args.seed,args.check)
