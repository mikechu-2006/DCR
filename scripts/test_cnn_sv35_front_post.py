import pytest
import torch

from scripts import cnn_sv35_front_post as post
from scripts import cnn_sv35_front_post_train as run

STATS = dict(mean=[0.] * 20, std=[1.] * 20)


def inputs():
    torch.manual_seed(100)
    x, od = torch.randn(2, 20, 320), torch.randn(2)
    p = torch.ones(2, 160)
    p[1, 100:] = 0
    return x, od, p, torch.tensor([320, 199])


@pytest.mark.parametrize('name', run.STRUCTURES)
def test_parameters(name):
    net = run.model(name)('H60', 1, STATS)
    run.f.attach(net)
    assert sum(p.numel() for p in net.parameters()) == run.PARAMS[name]
    assert net.radius == 1371
    assert len(net.local.blocks) == len(run.SPECS[name]['pre']) + len(run.SPECS[name]['post'])
    net(*inputs()).sum().backward()
    assert all(b.temporal.weight.grad.norm() > 0 for b in net.local.blocks)


@pytest.mark.parametrize('names', [
    ('S8-post', 'C640-post', 'S8-2-post', 'C640-2-post'),
    ('S8-2', 'C640-2'),
])
def test_matched_initialization(names):
    for arm in ('S', 'H60'):
        nets = [run.model(name)(arm, 0, STATS) for name in names]
        for other in nets[1:]:
            torch.testing.assert_close(nets[0].state_dict(), other.state_dict(), rtol=0, atol=0)


def test_post_order():
    net = run.model('S8-post')('H60', 1, STATS)
    trace = []
    for i, block in enumerate(net.local.blocks):
        block.register_forward_hook(lambda m, a, z, key=i: trace.append(key))
    net.attention.register_forward_hook(lambda m, a, z: trace.append('attention'))
    net.local.head.register_forward_hook(lambda m, a, z: trace.append('head'))
    net(*inputs())
    assert trace == list(range(16))[:8] + ['attention'] + list(range(8, 16)) + ['head']
    assert net.dilations == (1, 2, 3, 5, 7, 10, 15, 20) * 2
