import pytest
import torch
from scripts import cnn_sv35_front_candidates as c, cnn_sv35_size_train as size
from scripts.test_cnn_sv35_front import STATS, inputs


@pytest.mark.parametrize('name',c.PLANS)
def test_plan(name):
    far,near=c.PLANS[name]
    base='P0' if len(far)==6 else 'S8'
    net=c.build('H60',1,STATS,name)
    ref=c.Front('H60',1,STATS,name=base)
    torch.testing.assert_close(net.state_dict(),ref.state_dict(),rtol=0,atol=0)
    assert net.radius==1371
    assert (net.field-1)*5-27420==(640 if name.startswith('C640') else 1320)
    size.attach(net)
    assert sum(p.numel() for p in net.parameters())==(354885 if base=='P0' else 429381)
    for i,block in enumerate(net.local.blocks):
        layer=block.temporal
        if near and i>=len(far)-2:
            assert layer.rates==(far[i],*near)
            x=torch.randn(1,96,101,requires_grad=True)
            y=layer(x)
            for part,d in zip(y.split(layer.widths,dim=1),layer.rates,strict=True):
                dx,=torch.autograd.grad(part[:,:,50].sum(),x,retain_graph=True)
                assert dx.ne(0).any(1)[0].nonzero().flatten().tolist()==[50-d,50,50+d]
                assert dx.ne(0).any(2).all()
        else:
            assert layer.dilation==(far[i],)
    net(*inputs()).sum().backward()
    assert all(b.temporal.weight.grad.norm()>0 for b in net.local.blocks)
