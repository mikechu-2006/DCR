"""Wider 192/192/96 front end with the frozen H60 readout and paired trunk."""

import torch
from torch import nn

from dcr.beatsaber_njs import BeatSaberNJS


class BeatSaberNJS192(BeatSaberNJS):
    def __init__(self):
        before = torch.get_rng_state()
        super().__init__()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.set_rng_state(before)
            first = nn.Conv1d(128, 192, 5, padding=2)
            self.conv2 = nn.Conv1d(192, 192, 5, padding=2)
            self.conv3 = nn.Conv1d(192, 96, 5, padding=2, stride=2)
            self.conv1 = nn.Conv1d(129, 192, 5, padding=2)
            self.conv1.weight[:, :128].copy_(first.weight)
            self.conv1.weight[:, 128].zero_()
            self.conv1.bias.copy_(first.bias)
