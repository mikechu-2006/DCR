import pytest
import torch

from scripts import cnn_sv35_size_train as s

STATS=dict(mean=[0.]*20,std=[1.]*20)


@pytest.mark.parametrize('name',('H-P6',*s.JOBS))
def test_architecture(name):
    torch.manual_seed(7)
    post,stem,width=s.DIMS[name.split('-')[1]]
    x,od,p,n=torch.randn(2,20,82),torch.randn(2),torch.ones(2,41),torch.tensor([81,55])
    p[1,28:]=0
    warm,net=[s.make(arm,1,STATS,name=name) for arm in ('S','H60')]
    assert len(warm.local.blocks)==6+post
    assert net.local.conv2.in_channels==net.local.conv2.out_channels==stem
    assert net.local.conv3.out_channels==net.local.head.in_features==width
    assert net.attention.radius==1371 and net.attention.qkv.in_features==width
    assert sum(isinstance(getattr(b,'temporal',None),s.Split) for b in net.local.blocks)==(
        (4 if post==6 else 2) if name.startswith('A') else 0)
    assert net.local.conv1.weight[:,12:].count_nonzero()==0
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in warm.state_dict().items())
    if name.endswith('P6'):
        orig=s.bb.NoSV('H60',1,STATS) if name.startswith('H') else s.bb.model('H60',1,STATS,arch='A2-160')
        torch.testing.assert_close(net(x,od,p,n),orig(x,od,p,n),rtol=0,atol=0)
    s.attach(net)
    assert net.u_head.in_features==width
    visits=[]
    hook=net.attention.register_forward_hook(lambda m,a,z:visits.append(z.shape))
    d=net(x,od,p,n)
    assert len(visits)==1
    torch.testing.assert_close(d,warm(x,od,p,n),rtol=0,atol=0)
    d.sum().backward()
    assert net.attention.out.weight.grad.norm()>0
    hook.remove()
    with torch.no_grad():
        net.attention.out.weight.normal_()
        y=net(x,od,p,n)
        assert (y-d).abs().max()>1.e-5
        x[1,:,55:]=10
        torch.testing.assert_close(net(x,od,p,n),y)


@pytest.mark.parametrize('name',s.JOBS)
def test_all_stages(tmp_path,monkeypatch,name):
    """Run a tiny train, continuation, score and resume using the real optimizers."""
    import numpy as np
    torch.manual_seed(3)
    class Inputs:
        frames={k:80 for k in range(4)}
        step=None
        def __init__(self):
            self.cache=self
            self.x=torch.randn(4,20,80)
        def batch(self,ids):
            k=len(ids)
            return self.x[list(ids)],torch.arange(k,dtype=torch.float32),torch.ones(k,40),torch.full((k,),80)
        def set_step(self,step):
            self.step=step
    x,ids=Inputs(),dict(train=[0,1],val=[2,3])
    cfg=s.job.read(s.f.folder('D',1,'bt')/'config.json')
    cfg.update(size_arm=name)
    common={k:v for k,v in cfg.items() if k not in ('parent','parent_state','initial','steps','offset','total_views','stage',
        'objective','target','plan','link_init','end_lr','arm','variant','parameters','ridge')}
    def step():
        return ([0,1],np.array([0]),np.array([1]),np.array([1.],dtype='f'),np.array([1.],dtype='f'))
    ref=dict(steps=[1,2],views=[1,2],digest='synthetic')
    early=(x,ids,ref,[step(),step()],STATS,dict(common,schedule='synthetic'))
    late=(x,ids,dict(parent=ref,views=[1],digest='end'),[step()],STATS,common)
    monkeypatch.setattr(s,'prepare',lambda *a:(early,late))
    monkeypatch.setattr(s,'ROOT',tmp_path)
    monkeypatch.setattr(s.job,'DEVICE',torch.device('cpu'))
    monkeypatch.setattr(s.job,'runtime',lambda:{'gpu':'cpu'})
    s.run(name,1)
    ck=torch.load(tmp_path/name/'bt/1/final.pt',map_location='cpu',weights_only=True)
    assert ck['model']['u_head.weight'].abs().sum()>0
    assert ck['model']['attention.out.weight'].abs().sum()>0
    s.run(name,1)


def test_width_adapters_match_full_width():
    """Check both generalized code paths away from the identity initialization."""
    torch.manual_seed(17)
    net=s.make('H60',1,STATS,name='H-P6')
    s.attach(net)
    other=s.wide._HiddenAttention(96,net.radius,STATS)
    with torch.no_grad():
        for layer in [net.attention.out,net.attention.ffn[-1],net.u_head]:
            layer.weight.normal_(std=.05)
        other.load_state_dict(net.attention.state_dict())
        h=torch.randn(2,40,96)
        x,od,p,n=torch.randn(2,20,80),torch.randn(2),torch.ones(2,40),torch.tensor([80,51])
        p[1,26:]=0
        torch.testing.assert_close(other(h,x,n),net.attention(h,x,n),rtol=0,atol=0)
        class Batch:
            def batch(self,ids):
                return x,od,p,n
        args=(net,Batch(),[0,1],torch.device('cpu'))
        torch.testing.assert_close(s.narrow_features(*args),s.exp.du.features(*args),rtol=0,atol=0)
