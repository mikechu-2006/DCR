import json
import numpy as np
import pytest
import torch

from dcr.cnn_sv35_raster import _length, _nearest
from scripts import cnn_sv35_pool30_train as task
from scripts.cnn_sv35_blur_local import spread


@pytest.mark.parametrize('arm',task.ARMS)
def test_augmentation(arm):
    events=np.array([[1,0,2],[10,1,-1],[20,2,855],[20,3,71],[855,1,-1]])
    both,sigma=task.ARMS[arm]
    for phase in range(20):
        n=(_length(events,phase)+1)//2
        p=np.bincount(_nearest(events[:,0]+phase)//2,minlength=n).astype('f')
        task.redistribute(p,events,phase,both,sigma)
        ref=np.zeros(n)
        for start,_,end in events:
            w=.5 if both and end>=0 else 1.
            ref[round((start+phase)/10)//2]+=w
            if w!=1.:
                ref[round((end+phase)/10)//2]+=.5
        np.testing.assert_allclose(p,spread(ref,sigma),rtol=1e-6,atol=1e-8)
        assert abs(p.sum()-len(events))<1e-5


@pytest.mark.parametrize('seed',range(3))
def test_baseline(seed):
    path=task.old.PLAN/f'{seed}.npz'
    if not path.exists():
        pytest.skip('Archived training schedule absent')
    draws=task.exp.schedule.unpack(path)
    stats=task.job.read(task.exp.base.moments.STATS)
    parent=task.ROOT.parent/'equiv/HA'/str(seed)
    if not (parent/'joint/result.json').exists():
        pytest.skip('HA archive absent')
    ref=task.job.read(task.old.MANIFEST)['plans'][str(seed)]
    ctx=(None,None,ref,draws,stats,dict(seed=seed))
    net,cfg,_=task.exp.build(ctx,'A','warm')
    assert cfg['initial']==task.INITIAL[seed]
    for i,stage in enumerate(['warm','joint']):
        c=json.loads((parent/stage/'result.json').read_text())['config']
        assert c['schedule']==ref['prefix']
        assert c['plan']==task.train.plan_digest(draws[c['offset']:ref['steps'][i]])
        if not i:
            assert c['initial']==cfg['initial']
