import pytest
import torch
from scripts import cnn_sv35_backbone_train as bb

STATS = dict(mean=[0.]*20, std=[1.]*20)


@pytest.mark.parametrize("arch", bb.ARCHS)
def test_stages(arch):
    base = bb.NoSV("H60", 0, STATS)
    warm = bb.model("S", 0, STATS, arch=arch)
    net = bb.model("H60", 0, STATS, arch=arch)
    missing, extra = net.load_state_dict(warm.state_dict(), strict=False)
    expected = {"attention."+k for k in net.attention.state_dict()}
    if arch == "C":
        expected.add("local.skip.weight")
    assert set(missing) == expected and not extra
    if arch.startswith("A"):
        assert bb.old.job.rf.old.state_digest(base) == bb.old.job.rf.old.state_digest(net)
        actual = [getattr(b.temporal, "near", None) for b in net.local.blocks]
        assert actual == {"A1": [None,1,2,4,8,16], "A2-80": [None]*4+[4,4],
                          "A2-160": [None]*4+[8,8]}[arch]*2
    for obj in (base, net):
        bb.exp.attach(obj, "B")
        bb.exp.attach(obj, "U")
    assert net.field == 6001
    assert sum(p.numel() for p in net.parameters()) == 578373 + {"B": -34, "C": 96}.get(arch, 0)
    batch = (torch.randn(2,20,160), torch.zeros(2), torch.ones(2,80), torch.tensor([160,144]))
    batch[2][1,72:] = 0
    class Inputs:
        def batch(self, ids):
            return batch
    def features(obj):
        return bb.exp.du.features(obj, Inputs(), [0,1], torch.device("cpu"))
    pred = features(net)
    assert torch.isfinite(pred).all()
    pred.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for k,p in net.named_parameters() if k != "link")
    if arch == "C":
        torch.testing.assert_close(pred, features(base), rtol=0, atol=0)
        assert net.local.skip.weight.grad.abs().max() > 0
        with torch.no_grad():
            net.u_head.weight.normal_(std=.05)
            before = features(net)
            net.local.skip.weight.normal_(std=.05)
            after = features(net)
            assert torch.equal(before[:,1], after[:,1])
            assert not torch.equal(before[:,0], after[:,0])
    fresh = bb.model("H60", 0, STATS, arch=arch)
    bb.exp.attach(fresh, "B")
    bb.exp.attach(fresh, "U")
    fresh.load_state_dict(net.state_dict())
    torch.testing.assert_close(features(fresh), features(net), rtol=0, atol=0)
