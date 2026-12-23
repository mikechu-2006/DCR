"""Architecture prototypes for pre-attention dilation ablations. No training jobs."""
import torch
from torch import nn
from torch.nn import functional as F
from scripts.cnn_sv35_front import Front, DILATIONS

# Each entry describes the widest path. Additional rates apply to the last
# two blocks only. The number of filters on the widest path stays at 48
# when moving from two to three or four rates.
SHORT = (1,1,2,2,3,4,8,8)
PLANS = {
    'P0': (DILATIONS['P0'], ()),
    'A2-160-P0': (DILATIONS['P0'], (8,)),
    'S8': (DILATIONS['S8'], ()),
    'S8-2': (DILATIONS['S8'], (8,)),
    'S8-3': (DILATIONS['S8'], (8,4)),
    'S8-4': (DILATIONS['S8'], (8,4,2)),
    'C640': (SHORT, ()),
    'C640-2': (SHORT, (4,)),
    'C640-3': (SHORT, (4,2)),
    'C640-4': (SHORT, (4,2,1)),
}


class MultiRate(nn.Module):
    def __init__(self, conv, rates):
        super().__init__()
        self.rates = tuple(rates)
        self.widths = (48,) + (48//(len(rates)-1),)*(len(rates)-1)
        assert sum(self.widths)==96 and conv.weight.shape==(96,96,3)
        assert all(a>b>0 for a,b in zip(rates,rates[1:]))
        self.weight, self.bias = conv.weight, conv.bias

    def forward(self, x):
        kernels = self.weight.split(self.widths)
        biases = self.bias.split(self.widths)
        return torch.cat([F.conv1d(x,w,b,padding=d,dilation=d)
                          for w,b,d in zip(kernels,biases,self.rates,strict=True)],dim=1)


def build(arm, seed, stats, name):
    far, near = PLANS[name]
    net=Front(arm, seed, stats, name='P0' if len(far)==6 else 'S8')
    net.dilations=far
    for i,(block,d) in enumerate(zip(net.local.blocks,far,strict=True)):
        block.temporal.padding=block.temporal.dilation=(d,)
        if near and i>=len(far)-2:
            block.temporal=MultiRate(block.temporal,(d,*near))
    return net
