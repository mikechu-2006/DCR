"""H60 gradient, repeated chart, order, replay and frozen schedule controls."""
from copy import deepcopy
import numpy as np
import pytest
import torch

from scripts import cnn_sv35_midtrain_train as mt
from scripts import cnn_sv35_curve_midpoint as mid


class Charts:
    frames = {9: 80, 2: 40, 6: 40}

    def batch(self, ids):
        n = max(self.frames[i] for i in ids)
        x = torch.stack([torch.randn(20, n, generator=torch.Generator().manual_seed(i)) for i in ids])
        return x, torch.tensor(ids)/5, torch.ones(len(ids), n//2), torch.tensor([self.frames[i] for i in ids])


def network():
    net = mt.exp.base.NoSV("H60", 0, dict(mean=[0.]*20, std=[1.]*20))
    mt.exp.attach(net, "B")
    mt.exp.attach(net, "U")
    with torch.no_grad():
        net.od_slope.fill_(.2)
        net.link.copy_(torch.tensor([.1, .07]))
        net.u_head.weight.normal_(std=.02)
    return net


def update(net, limit, mix, delta):
    item = ([9, 2, 6], np.array([0, 2, 0]), np.array([1, 1, 2]),
            np.array([1., 0., .5], 'f'), np.array([.5, .3, .2], 'f'))
    args = net, torch.optim.SGD(net.parameters(), lr=.01), Charts(), item, torch.device('cpu'), limit
    if mix is None:
        return mt.old.joint.step(*args)
    return mt.step(*args, mix=mix, budgets={id(item): np.array(delta, 'f')})


@pytest.mark.parametrize('limit', [80, 500])
def test_matches_original(limit):
    torch.manual_seed(123)
    src = network()
    ref = deepcopy(src)
    result = update(ref, limit, None, None)
    for mix in (.5, 1.):
        net = deepcopy(src)
        np.testing.assert_allclose(update(net, limit, mix, [.16]*3), result, rtol=1e-5)
        for p, q in zip(net.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-4)


def test_mixed_loss_and_replay():
    torch.manual_seed(42)
    src = network()
    def run(mode, limit):
        net = deepcopy(src)
        value = update(net, limit, mode, [.09, .7, .25])
        return value[0], torch.cat([p.grad.flatten() for p in net.parameters()])*max(1., value[1])
    a, ga = run(None, 80)
    b, gb = run(1., 80)
    f, gf = run(.5, 80)
    assert abs(b-a) > 1e-5
    assert f == pytest.approx(.5*(a+b))
    torch.testing.assert_close(gf, .5*(ga+gb), atol=3e-6, rtol=2e-4)
    # Keep the same microbatches but allow one-pass backpropagation.
    value, single = run(.5, 120)
    assert value == pytest.approx(f)
    torch.testing.assert_close(single, gf, atol=3e-6, rtol=2e-4)


def test_mapping():
    x, y = np.log([.035, .1, .005, .01]), np.log([.035, .1, .005, .04])
    d = mt.plan.budget(x, y)
    np.testing.assert_array_equal(d, mt.plan.budget(y, x))
    np.testing.assert_allclose(d, mid.coord((x+y)/2, .6, .7)**2)


@pytest.mark.parametrize("seed", range(3))
def test_paired(seed):
    directory = mt.plan.old.PLAN
    if not (mt.plan.PLAN / f"{seed}.npy").exists():
        pytest.skip("requires local plans")
    draws = mt.exp.schedule.unpack(directory / f"Old90{seed}.npz")
    cfg = mt.job.read(mid.c.scan.folder(seed) / 'config.json')
    assert cfg["plan"] == mt.train.plan_digest(draws)
    aligned = mt.thresholds(seed, cfg, draws)
    assert len(draws) == len(aligned) == cfg["steps"]
    assert all(len(aligned[id(i)]) == len(i[1]) for i in draws)
