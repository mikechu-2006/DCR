import pytest
import torch
from scripts import cnn_sv35_a2160_depth as depth

STATS = dict(mean=[0.]*20, std=[1.]*20)


@pytest.mark.parametrize("extra", [1,2])
def test_depth(extra):
    models = []
    for parallel in (True,False):
        warm = depth.build("S",1,STATS,extra=extra,parallel=parallel)
        net = depth.build("H60",1,STATS,extra=extra,parallel=parallel)
        missing, unused = net.load_state_dict(warm.state_dict(), strict=False)
        assert set(missing) == {"attention."+k for k in net.attention.state_dict()} and not unused
        assert net.radius == 1371 and net.field == 6001+256*extra
        for obj in ("B","U"):
            depth.bb.exp.attach(net,obj)
        assert sum(p.numel() for p in net.parameters()) == 578373+74496*extra
        models.append(net)
    assert depth.bb.old.job.rf.old.state_digest(models[0]) == depth.bb.old.job.rf.old.state_digest(models[1])
    batch = torch.randn(2,20,384)
    weights = torch.ones(2,192)
    weights[1,150:] = 0
    scores = []
    for net in models:
        trace = []
        def mark(name):
            def hook(*_):
                trace.append(name)
            return hook
        for end in (5,11):
            for layer in net.local.blocks[end]:
                layer.register_forward_hook(mark(end))
        net.attention.register_forward_hook(mark("attn"))
        score, info = net(batch, torch.zeros(2), weights, torch.tensor([384,300]),return_details=True)
        assert trace == [5]*(1+extra)+["attn"]+[11]*(1+extra)
        assert not info["r"][1,150:].count_nonzero()
        score.sum().backward()
        scores.append(score.detach())
        for end in (5,11):
            for layer in net.local.blocks[end]:
                g = layer.temporal.weight.grad
                assert g.abs().max() > 0 and torch.isfinite(g).all()
    assert not torch.equal(*scores)
