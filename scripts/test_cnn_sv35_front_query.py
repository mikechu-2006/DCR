import pytest
import torch

from scripts import cnn_sv35_front_candidates as candidates
from scripts import cnn_sv35_front_query as query
from scripts import cnn_sv35_front_query_train as run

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
    assert sum(p.numel() for p in net.query_readout.parameters()) == 84673
    assert net.radius == 1371 and net.attention is not None
    assert len(net.local.blocks) == len(run.SPECS[name]['pre'])
    net(*inputs()).sum().backward()
    assert all(b.temporal.weight.grad.norm() > 0 for b in net.local.blocks)
    assert net.query_readout.head[-1].weight.count_nonzero() == 0


@pytest.mark.parametrize('name', run.STRUCTURES)
def test_common_initialization(name):
    for arm in ('S', 'H60'):
        base = candidates.build(arm, 0, STATS, query.BASE[name])
        net = run.model(name)(arm, 0, STATS)
        common = {k: v for k, v in net.state_dict().items()
                  if not k.startswith('query_readout.')}
        expected = base.state_dict()
        assert set(common) == set(expected)
        for key, value in expected.items():
            torch.testing.assert_close(common[key], value, rtol=0, atol=0)
    left = run.model(name)('S', 0, STATS).query_readout.state_dict()
    right = run.model(name)('H60', 0, STATS).query_readout.state_dict()
    assert set(left) == set(right)
    for key in left:
        torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)


@pytest.mark.parametrize('name', run.STRUCTURES)
def test_zero_residual_matches_base(name):
    base = candidates.build('H60', 2, STATS, query.BASE[name])
    net = run.model(name)('H60', 2, STATS)
    with torch.no_grad():
        for key, value in base.state_dict().items():
            torch.testing.assert_close(net.state_dict()[key], value, rtol=0, atol=0)
        torch.testing.assert_close(net(*inputs()), base(*inputs()), rtol=0, atol=0)


def test_warm_ignores_decoder():
    net = run.model('C640-Q')('S', 0, STATS)
    assert net.attention is None
    x, od, p, lengths = inputs()
    original = net(x, od, p, lengths).detach()
    with torch.no_grad():
        net.query_readout.head[-1].weight.fill_(2.)
        net.query_readout.head[-1].bias.fill_(3.)
        changed = net(x, od, p, lengths)
    torch.testing.assert_close(original, changed, rtol=0, atol=0)


def test_query_mask_and_empty_rows():
    torch.manual_seed(3)
    dec = query.QueryReadout()
    h = torch.randn(2, 7, 96)
    mask = torch.zeros(2, 7, dtype=torch.bool)
    mask[0, :3] = True
    out = dec(h, mask)
    assert torch.isfinite(out).all() and out[1].item() == 0.
    with torch.no_grad():
        dec.head[-1].weight.normal_(std=.1)
        dec.head[-1].bias.zero_()
    out = dec(h, mask)
    assert torch.isfinite(out).all() and out[1].item() == 0.


def test_decoder_grad():
    net = run.model('A2-160-P0-Q')('H60', 0, STATS)
    with torch.no_grad():
        net.query_readout.head[-1].weight.normal_(std=.1)
        net.query_readout.head[-1].bias.zero_()
    score = net(*inputs())
    score.sum().backward()
    for parameter in net.query_readout.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert net.query_readout.query.grad.norm() > 0
    assert net.query_readout.head[-1].weight.grad.norm() > 0
