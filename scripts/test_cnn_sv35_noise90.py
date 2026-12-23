import torch
import numpy as np
import pytest
from scripts import cnn_sv35_noise90_train as run
from scripts import test_cnn_sv35_midtrain as sample


def test_link_gradient():
    x=torch.tensor([-12.,-1.,0.,1.,12.],dtype=torch.float64,requires_grad=True)
    link=torch.tensor([1.17,.084],dtype=torch.float64,requires_grad=True)
    with run.noise_link():
        logit,penalty=run.exp.link_logits(x,'B',link)
    p=link[1]/2+(1-link[1])*torch.sigmoid(link[0]*x)
    torch.testing.assert_close(logit,torch.logit(p))
    expected=.0005*((link[0]-1)**2+link[1]**2)
    torch.testing.assert_close(penalty,expected)
    for g,h in zip(torch.autograd.grad((logit**2).sum()+penalty,(x,link)),
                   torch.autograd.grad((torch.logit(p)**2).sum()+expected,(x,link))):
        torch.testing.assert_close(g,h)


@pytest.mark.parametrize('limit',[80,500])
def test_joint_step(limit):
    torch.manual_seed(23)
    model=sample.network()
    with torch.no_grad():
        model.link.copy_(torch.tensor([.9,.1]))
    old=run.exp.link_logits
    with run.noise_link():
        loss,norm=sample.update(model,limit,None,None)
    assert old is run.exp.link_logits
    assert loss>0 and np.isfinite(norm) and model.link.grad.abs().min()>0
    assert model.u_head.weight.grad.norm()>0 and model.local.conv1.weight.grad.norm()>0
    assert .5<=model.link[0]<=3 and 0<=model.link[1]<=.3


@pytest.mark.parametrize('seed',range(3))
def test_checkpoint(seed):
    if not (run.ROOT/'init.json').exists():
        pytest.skip('Needs Old50 and Old90')
    prior=run.job.read(run.old.ROOT/'V'/str(seed)/'result.json')
    cfg=prior['config']
    stats=run.job.read(run.exp.base.moments.STATS)
    ids=run.old.p4.chart_table()
    ctx=None,{'train':ids.index[ids.split=='train'].tolist()},None,None,stats,dict(seed=seed)
    model,info,plan=run.build(ctx)
    assert info['offset']==cfg['offset']+cfg['steps'] and len(plan)==7042
    assert info['objective']=='heteroscedastic_noise' and info['ridge']==.001
    with torch.no_grad():
        model.link.copy_(torch.tensor(prior['link']))
    assert run.job.rf.old.state_digest(model)==prior['state']
