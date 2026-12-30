import pytest
import torch

from scripts import cnn_sv35_front_candidates as candidates
from scripts import cnn_sv35_front_skip as skip
from scripts import cnn_sv35_front_skip_train as run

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
    assert net.radius == 1371 and net.attention is not None
    assert len(net.local.blocks) == 6
    if name == 'P0-R':
        assert not hasattr(net, 'skip_readout')
    else:
        assert all(head[-1].weight.count_nonzero() == 0 for head in net.skip_readout.heads)
    net(*inputs()).sum().backward()
    assert all(b.temporal.weight.grad.norm() > 0 for b in net.local.blocks)


@pytest.mark.parametrize('name', run.STRUCTURES)
def test_base_initialization(name):
    base = candidates.build('H60', 0, STATS, 'P0')
    net = run.model(name)('H60', 0, STATS)
    common = {k: v for k, v in net.state_dict().items()
              if not k.startswith('skip_readout.')}
    assert set(common) == set(base.state_dict())
    for key, value in base.state_dict().items():
        torch.testing.assert_close(common[key], value, rtol=0, atol=0)


@pytest.mark.parametrize('name', skip.SKIP_STRUCTURES)
def test_zero_skip_matches_p0(name):
    base = candidates.build('H60', 2, STATS, 'P0')
    net = run.model(name)('H60', 2, STATS)
    with torch.no_grad():
        torch.testing.assert_close(net(*inputs()), base(*inputs()), rtol=0, atol=0)


@pytest.mark.parametrize('name', skip.SKIP_STRUCTURES)
def test_warm_ignores_skip(name):
    net = run.model(name)('S', 0, STATS)
    x, od, p, lengths = inputs()
    original = net(x, od, p, lengths).detach()
    with torch.no_grad():
        for head in net.skip_readout.heads:
            head[-1].weight.fill_(2.)
            head[-1].bias.fill_(3.)
        changed = net(x, od, p, lengths)
    torch.testing.assert_close(original, changed, rtol=0, atol=0)


def test_skip_grad_and_masked_features():
    net = run.model('P0-SKIP6')('H60', 0, STATS)
    with torch.no_grad():
        for head in net.skip_readout.heads:
            head[-1].weight.normal_(std=.1)
            head[-1].bias.zero_()
    net(*inputs()).sum().backward()
    for parameter in net.skip_readout.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert net.skip_readout.heads[0][-1].weight.grad.norm() > 0


def test_skip_readout_empty_mask():
    torch.manual_seed(3)
    head = skip.SkipReadout((6,))
    with torch.no_grad():
        head.heads[0][-1].weight.normal_(std=.1)
    features = [torch.randn(2, 7, 96)]
    valid = torch.zeros(2, 7, 1, dtype=torch.bool)
    out = head(features, valid)
    assert torch.isfinite(out).all() and out.count_nonzero() == 0
