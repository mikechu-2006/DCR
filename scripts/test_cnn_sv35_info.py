"""CPU checks for independent frozen probes."""
import numpy as np
import torch
from scripts import cnn_sv35_info_read as read, cnn_sv35_info_repr as rep
from scripts import cnn_sv35_info as info


def test_sorted_ragged_pool():
    rng = np.random.default_rng(0)
    counts = np.array([11, 600, 7, 4, 507, 2, 500, 703, 1])
    mass = torch.tensor(rng.integers(1,5,counts.sum()), dtype=torch.float32)
    data = read.layout(counts,mass)
    z = torch.tensor(rng.normal(size=mass.shape),dtype=torch.float32,requires_grad=True)
    pooled = read.scores(z,*data)
    actual = []
    begin=0
    for count in counts:
        ss = slice(begin,begin+count)
        actual.append(read.square_threshold(z[ss][None],mass[ss][None],delta=.16)[0])
        begin += count
    truth = torch.cat(actual)
    torch.testing.assert_close(pooled,truth)
    g = torch.autograd.grad(pooled.sum(),z)[0]
    g0 = torch.autograd.grad(truth.sum(),z)[0]
    torch.testing.assert_close(g,g0)


def test_pca():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300,6)) @ rng.normal(size=(6,64))
    mu,q,f,d = rep.pca(x)
    assert np.all(np.diff(f)>=0) and d['99']<=6
    np.testing.assert_allclose((x-mu) @ q[:,:6] @ q[:,:6].T+mu,x,atol=1e-5)


def test_compression_identity(monkeypatch):
    monkeypatch.setattr(info,'DEV',torch.device('cpu'))
    stats = dict(mean=[0.]*20,std=[1.]*20)
    net = info.bb.NoSV('H60',0,stats)
    x, od, p, n = torch.randn(2,20,100),torch.zeros(2),torch.ones(2,50),torch.tensor([99,61])
    p[1,31:] = 0
    with torch.no_grad():
        d = net(x,od,p,n)
        for key in ('conv1','conv2','h0','h6','hA','h9','h12'):
            size = 64 if key.startswith('conv') else 96
            h,v = rep.intervention(net,key,np.ones(size,'f'),np.eye(size,dtype='f'),size)
            v['frames'] = torch.arange(100)[None,:,None] < n[:,None,None]
            v['tokens'] = v['frames'][:,::2]
            torch.testing.assert_close(net(x,od,p,n),d)
            h.remove()
