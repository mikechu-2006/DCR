"""Check subgradients, event weights, padding and integration with S and H60."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from scripts.cnn_sv35_pool90 import s, rf, pooling, NAMES


class PoolControl(unittest.TestCase):
    def test_reference(self):
        g=torch.Generator().manual_seed(20261227)
        for name in NAMES:
            for _ in range(10):
                r=torch.randn(3,100,generator=g,requires_grad=True)
                p=torch.randint(0,5,r.shape,generator=g).float()/2
                v,w=pooling(name)(r,p,.4**2)
                v.sum().backward()
                torch.testing.assert_close(r.grad,w)
                torch.testing.assert_close(w.sum(1),torch.ones(3))
                for z,m,score in zip(r.detach().numpy(),p.numpy(),v):
                    values=np.sort(np.repeat(z,(2*m).astype(int)))[::-1]
                    if name=='PoolTop10':
                        values=np.repeat(values,10)[:len(values)]
                    self.assertAlmostEqual(float(values.mean()),score.item(),places=5)

    def test_boundary_ties(self):
        r=torch.tensor([[0.,4.,4.,5.,100.]])
        p=torch.tensor([[45.,2.,2.,1.,0.]])
        v,w=pooling('PoolTop10')(r,p,.4**2)
        torch.testing.assert_close(v,torch.tensor([4.2]))
        torch.testing.assert_close(w,torch.tensor([[0.,.4,.4,.2,0.]]))

    def test_forward_integration(self):
        torch.manual_seed(0)
        for stage in ('S','H60'):
            net=s.BaseNoSV(stage,0,dict(mean=[0.]*20,std=[1.]*20))
            x=torch.randn(1,20,120)
            p=torch.ones(1,60)
            for name in NAMES:
                with patch.object(rf,'square_threshold',pooling(name)):
                    d,info=net(x,torch.zeros(1),p,torch.tensor([120]),return_details=True)
                    r=info['r']
                    expected=r.mean(1) if name=='PoolMean' else r.topk(6).values.mean(1)
                    torch.testing.assert_close(d,expected)
                    torch.testing.assert_close(torch.autograd.grad(d.sum(),r)[0],info['w'])

if __name__=='__main__':
    unittest.main()
