"""Resume or launch post-batch training with a higher memory cap."""
import argparse
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front_post_train as run

RESERVED = 'GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5'

parser = argparse.ArgumentParser()
parser.add_argument('name', choices=run.STRUCTURES)
parser.add_argument('seed', type=int, choices=range(3))
args = parser.parse_args()
os.umask(0o077)
uuid = os.environ['CUDA_VISIBLE_DEVICES']
assert uuid.startswith('GPU-') and ',' not in uuid and uuid != RESERVED
torch.cuda.set_per_process_memory_fraction(
    min(1., 12 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
run.run(args.name, args.seed)
