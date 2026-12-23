"""Check insertion order, matched initialization and sliding window boundaries."""
import pytest
import torch
from scripts import cnn_sv35_front as front, cnn_sv35_size_train as prior
from dcr.cnn_rf_attention import _chunk

STATS = dict(mean=[0.]*20, std=[1.]*20)


def inputs():
    torch.manual_seed(100)
    x, od = torch.randn(2,20,320), torch.randn(2)
    p = torch.ones(2,160)
    p[1,100:] = 0
    return x, od, p, torch.tensor([320,199])


@pytest.mark.parametrize('name', front.DILATIONS)
def test_order(name):
    net = front.Front('H60',1,STATS,name=name)
    warm = front.Front('S',1,STATS,name=name)
    assert net.radius == 1371
    assert net.field == {'D8':5529, 'D16':5561}.get(name,5749)
    assert len(net.local.blocks) == len(front.DILATIONS[name])
    trace = []
    for i, block in enumerate(net.local.blocks):
        assert block.temporal.dilation == (front.DILATIONS[name][i],)
        block.register_forward_hook(lambda m, a, z, key=i: trace.append(key))
    net.attention.register_forward_hook(lambda m,a,z: trace.append('attention'))
    net.local.head.register_forward_hook(lambda m,a,z: trace.append('head'))
    batch = inputs()
    d = net(*batch)
    assert trace == list(range(len(net.local.blocks))) + ['attention','head']
    torch.testing.assert_close(warm(*batch),d,rtol=0,atol=0)
    d.sum().backward()
    assert net.attention.out.weight.grad.norm()>0
    assert all(b.temporal.weight.grad.norm()>0 for b in net.local.blocks)


@pytest.mark.parametrize('layers',[8,16])
def test_same_initial_state(layers):
    a,b=[front.Front('H60',0,STATS,name=f'{k}{layers}') for k in 'DS']
    torch.testing.assert_close(a.state_dict(),b.state_dict(),rtol=0,atol=0)


def test_reference():
    # Use non-identity attention to detect any change in insertion position.
    old = prior.make('H60',1,STATS,name='H-P0')
    with torch.no_grad():
        old.attention.out.weight.normal_(std=.03)
        old.attention.ffn[-1].weight.normal_(std=.03)
        old.od_slope.fill_(.5)
    new = front.Front('H60',1,STATS,name='P0')
    new.load_state_dict(old.state_dict())
    batch=inputs()
    torch.testing.assert_close(new(*batch,return_details=True),old(*batch,return_details=True),rtol=0,atol=0)


def test_crosses_sixty_seconds():
    # Uniform attention at 59.90s. A value at 60.10s and the two endpoints
    # must contribute, values one step farther out must be excluded.
    pos = torch.arange(5000)
    q = torch.zeros(1,len(pos),4,24)
    v = q.clone().requires_grad_()
    valid = torch.ones(1,len(pos),dtype=torch.bool)
    i, radius = 2995, 1371
    result = _chunk(q,q,v,valid,pos,i,i+1,radius)
    result.sum().backward()
    nonzero = v.grad[0,:,0,0].nonzero().flatten()
    assert 3005 in nonzero
    assert torch.equal(nonzero,torch.arange(i-radius,i+radius+1))


@pytest.mark.parametrize('name',['H-D8','H-S8','H-D16','H-S16'])
def test_training(name, tmp_path, monkeypatch):
    """Reuse the Size50 smoke test for all three stages with the new front end."""
    from scripts import cnn_sv35_front_train as run, test_cnn_sv35_size
    monkeypatch.setattr(prior,'make',run.make)
    monkeypatch.setattr(prior,'JOBS',run.JOBS)
    test_cnn_sv35_size.test_all_stages(tmp_path,monkeypatch,name)
