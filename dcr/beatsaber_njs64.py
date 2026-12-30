"""Narrow front end for the matched Beat Saber H60 experiment."""

import torch
from torch import nn

from dcr.beatsaber_njs import BeatSaberNJS


class BeatSaberNJS64(BeatSaberNJS):
    """Only change the first two hidden widths. Preserve the paired trunk RNG."""

    def __init__(self):
        before = torch.get_rng_state()
        super().__init__()
        # Replay the stem initialization stream. No change to the random draws
        # used by the baseline's residual blocks, attention or readouts.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.set_rng_state(before)
            first = nn.Conv1d(128, 64, 5, padding=2)
            self.conv2 = nn.Conv1d(64, 64, 5, padding=2)
            self.conv3 = nn.Conv1d(64, 96, 5, padding=2, stride=2)
            self.conv1 = nn.Conv1d(129, 64, 5, padding=2)
            self.conv1.weight[:, :128].copy_(first.weight)
            self.conv1.weight[:, 128].zero_()
            self.conv1.bias.copy_(first.bias)
