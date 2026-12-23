"""Check the single-query shortcut against an entire held-out chart."""
import numpy as np
import torch
from scripts import cnn_sv35_front_gradient as g


def test_input_sensitivity():
    a=np.load(g.PARENT/'H60/0/grad.npz')
    j=int(np.argmin(a['tokens']))
    bid,t=int(a['ids'][j]),int(a['tokens'][j])
    x,_,p,lengths=g.f.ev.p4.ChartCache().batch([bid])
    net=g.load('S8',0,g.f.ev.job.read(g.f.ROOT/'validation.json')['audit'])
    x=x.requires_grad_()
    h=[]
    hook=net.local.blocks[-1].register_forward_hook(lambda mod,arg,out:h.append(out[:,t]))
    _,info=net(x,torch.zeros(1),p,lengths,return_details=True)
    hook.remove()
    r=info['r'][0,t]
    rng=np.random.default_rng([g.e1.SEED,bid,1])
    probes=torch.tensor(rng.standard_normal((4,1,96)),dtype=torch.float32)
    for output,rad in [(False,160),(True,3000)]:
        crop=slice(2*t-rad,2*t+rad+2)
        m,y=g.measure(net,x[:,:12,crop],torch.tensor([t]),probes,output)
        target=r[None] if output else h[0]
        torch.testing.assert_close(y,target,atol=1e-5,rtol=1e-5)
        scores=[r] if output else [(h[0]*z).sum() for z in probes]
        grad=sum(torch.autograd.grad(z,x,retain_graph=True)[0][:,:12].abs().sum(1) for z in scores)
        grad=grad/grad.sum()
        np.testing.assert_allclose(m,grad[:,crop].numpy(),atol=2e-6,rtol=2e-4)
        assert torch.count_nonzero(grad[:,:crop.start])==torch.count_nonzero(grad[:,crop.stop:])==0
