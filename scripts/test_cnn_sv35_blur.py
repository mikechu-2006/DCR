import numpy as np
import torch
from scripts.cnn_sv35_blur_export import SIGMA_MS, blur, square_threshold
from scripts.cnn_sv35_blur_local import roots, spread
from scripts.cnn_sv35_blur_mass import counts


def test_heads_tails_and_taps():
    ev=np.array([[0,0,60],[20,1,-1],[20,2,60],[40,3,41]])
    p,q=counts(ev)
    np.testing.assert_array_equal(p,[1,2,1,0])
    np.testing.assert_array_equal(q/2,[.5,1.5,1.,1.])


def test_spread_and_roots():
    rng=np.random.default_rng(8)
    for n in [1,7,791]:
        p=rng.integers(0,5,size=n)/2
        p[0]=1
        weights=np.stack([spread(p,s) for s in SIGMA_MS])
        np.testing.assert_allclose(weights.sum(1),p.sum())
        padded=torch.tensor(np.pad(p,(0,9))[None])
        valid=torch.arange(n+9)[None]<n
        ref=torch.cat([blur(padded,valid,s) for s in SIGMA_MS])
        np.testing.assert_allclose(ref[:,:n],weights,atol=1e-11)
        assert (ref[:,n:]==0).all()
        for r in (np.ones(n,np.float32),rng.normal(size=n).astype(np.float32)):
            scores=np.broadcast_to(r.astype(float),weights.shape).copy()
            expected=np.stack([square_threshold(torch.tensor(scores),torch.tensor(weights),a*a)[0].numpy()
                               for a in (.4,.6)],axis=1)
            np.testing.assert_allclose(roots(r,weights),expected,atol=1e-9,rtol=0)
