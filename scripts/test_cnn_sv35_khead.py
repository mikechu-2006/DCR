"""Offline checks for frozen Old90 readout diagnostics."""
import pytest
import torch
from dcr.cnn_history import square_threshold
from scripts.cnn_sv35_khead_train import TokenHead, pool, merge, projection, TAU
from scripts.cnn_sv35_khead_cache import gram


@pytest.mark.parametrize('k',[1,2,4,8])
def test_pool(k):
    torch.manual_seed(11)
    p=torch.randint(0,5,(12,1025)).float()
    p[0]=0
    p[0,40]=1
    r=torch.randn(12,k,1025,requires_grad=True)
    with torch.no_grad():
        r[2,:,4]=20
    ref,w=square_threshold(r.flatten(0,1),p.repeat_interleave(k,0),TAU**2)
    z=pool(r,p)
    torch.testing.assert_close(z.flatten(),ref,atol=5e-6,rtol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(z.sum(),r)[0],w.view_as(r),atol=2e-6,rtol=1e-5)


def test_order():
    # Per-time winners change. Merging before pooling gives a different score.
    r=torch.tensor([[[2.,0.],[0.,2.]]])
    p=torch.ones(1,2)
    assert (pool(merge(r)[:,None,:],p)[:,0]-merge(pool(r,p))).abs().item()>.05
    torch.testing.assert_close(merge(r.expand(1,-1,-1).flip(1)),merge(r))


def test_features():
    torch.manual_seed(67)
    data=[torch.randn(n,96).bfloat16() for n in (13,10,22,11,16,25,23,9)]
    x=torch.nn.utils.rnn.pad_sequence(data,batch_first=True).float().flatten(1)
    g=gram(data,'cpu',6)
    torch.testing.assert_close(g,x@x.T,atol=.002,rtol=.00005)
    n=5
    f,_=projection(g,n)
    z=x-x[:n].mean(0)
    z=z/(z[:n].square().sum(1).mean()/n).sqrt()
    torch.testing.assert_close(f@f[:n].T,z@z[:n].T,atol=1e-5,rtol=1e-5)
    # The training coordinates do not depend on validation examples.
    u,_=projection(g[:n,:n],n)
    torch.testing.assert_close(u,f[:n])


def test_duplicate_inputs_and_explicit_flat_mlp():
    torch.manual_seed(27)
    x=torch.randn(7,47,dtype=torch.double)
    x[3]=x[1]
    n=4
    coords,_=projection(x@x.T,n)
    assert coords.size(1)==3
    # Rotate the first layer back into the original zero-padded input space.
    raw=x-x[:n].mean(0)
    raw=raw/(raw[:n].square().sum(1).mean()/coords.size(1)).sqrt()
    w=torch.randn(3,4,dtype=torch.double)
    # Use the uncentered basis, since centering first would remove a direction.
    xt=x[:n]/(x@x.T)[:n,:n].diagonal().mean().sqrt()
    g=x@x.T
    eigen,v=torch.linalg.eigh(g[:n,:n]/g[:n,:n].diagonal().mean())
    select=eigen>1e-7
    dense=xt.T@(v[:,select]/eigen[select].sqrt())@w
    torch.testing.assert_close(raw@dense,coords.double()@w,atol=2e-6,rtol=1e-6)


def test_same_start():
    torch.manual_seed(12)
    pre=TokenHead('pre4')
    torch.manual_seed(12)
    post=TokenHead('post4')
    torch.testing.assert_close(pre.head.weight,post.head.weight)
    x,r,p=torch.randn(3,19,96),torch.randn(3,19),torch.rand(3,19)
    for m in [pre,post]:
        m(x,r,p).sum().backward()
        assert m.head.weight.grad.abs().sum()>0
