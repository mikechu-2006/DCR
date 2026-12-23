import pytest
import torch

from scripts import cnn_sv35_front_scales_train as run
from scripts import cnn_sv35_backbone_train as backbone
from scripts.cnn_sv35_train import NoSV

STATS = dict(mean=[0.] * 20, std=[1.] * 20)


@pytest.mark.parametrize('name', run.STRUCTURES)
def test_parameters(name):
    net = run.model(name)('H60', 1, STATS)
    run.f.attach(net)
    assert sum(p.numel() for p in net.parameters()) == run.PARAMS[name]
    assert net.radius == 1371


def test_matched_initialization():
    pairs = [
        ('P0', 'A2-160-P0'),
        ('S8', 'C640'),
    ]
    for arm in ('S', 'H60'):
        for left, right in pairs:
            a, b = [run.model(k)(arm, 0, STATS) for k in (left, right)]
            torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
        full = NoSV(arm, 0, STATS)
        a2 = run.model('A2-160')(arm, 0, STATS)
        torch.testing.assert_close(a2.state_dict(), full.state_dict(), rtol=0, atol=0)


def test_a2160_matches_old_full_network():
    old = backbone.model('H60', 1, STATS, arch='A2-160')
    new = run.model('A2-160')('H60', 1, STATS)
    torch.testing.assert_close(new.state_dict(), old.state_dict(), rtol=0, atol=0)
    torch.manual_seed(11)
    x, od = torch.randn(2, 20, 320), torch.randn(2)
    p = torch.ones(2, 160)
    p[1, 100:] = 0
    n = torch.tensor([320, 199])
    old.eval(); new.eval()
    with torch.no_grad():
        torch.testing.assert_close(new(x, od, p, n), old(x, od, p, n), rtol=0, atol=0)


@pytest.mark.parametrize('name', run.STRUCTURES)
def test_fields(name):
    cfg = run.fields(name)
    assert cfg['structure'] == name
    assert cfg['front_radius_ms'] == 60 + 20 * sum(run.SPECS[name]['pre'])
    assert cfg['attention_radius'] == 1371
    assert set(cfg['arch_sources']) == {
        'cnn_sv35_front_scales_train.py', 'cnn_sv35_front.py', 'cnn_sv35_front_candidates.py'}
