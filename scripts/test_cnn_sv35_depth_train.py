"""Exercise the four real stage transitions with a tiny synthetic comparison."""
import copy
import numpy as np
import pytest
import torch

from scripts import cnn_sv35_depth_train as t
from dcr.cnn_sv35_raster import _length


@pytest.mark.parametrize("arm", t.ARMS)
def test_depth_run(arm, tmp_path, monkeypatch):
    cache = t.pool.PoolView.__new__(t.pool.PoolView)
    cache.seed,cache.step,cache.jitter,cache.soft,cache.soft_pool = 1,None,True,False,False
    cache.both,cache.sigma = True,0
    cache._training = {1,2}
    cache._events = {1:np.array([[0,1,400],[200,0,-1]]),2:np.array([[0,0,-1],[310,2,690]])}
    cache.frames = {i:_length(v) for i,v in cache._events.items()}
    inputs = t.job.rf.old.Inputs(cache,{1:0.,2:0.1})
    p = inputs.batch([1])[2][0]
    assert p[0] == p[20] == .5 and p[10] == 1 and p.sum() == 2
    batch = ([1,2],np.array([0]),np.array([1]),np.ones(1,dtype='f'),np.ones(1,dtype='f'))
    stats = dict(mean=[0.]*20,std=[1.]*20)
    def context():
        return (inputs,dict(train=[1,2],val=[1,2]),dict(steps=[1,2,3],views=[1,2,3]),
                [copy.deepcopy(batch) for _ in range(3)],stats,dict(seed=1,max_frames=480000))
    monkeypatch.setattr(t,"ROOT",tmp_path)
    monkeypatch.setattr(t,"context",context)
    monkeypatch.setattr(t.job,"DEVICE",torch.device("cpu"))
    monkeypatch.setattr(t.job,"runtime",lambda: {})
    monkeypatch.setattr(t.old.sample,"STEPS",1)
    monkeypatch.setattr(t.old,"PLAN",tmp_path)
    path = tmp_path/"Old901.npz"
    path.touch()
    ref = dict(sha256=t.train.digest(path),digest=t.train.plan_digest([batch]),retained=1,drawn=1)
    monkeypatch.setattr(t.exp.schedule,"unpack",lambda f:[batch])
    monkeypatch.setattr(t.old,"MANIFEST",tmp_path/"plans.json")
    t.train.dump(t.old.MANIFEST,dict(suffix={"1":dict(arms=dict(Old90=ref))}))
    t.run(arm)
    root = tmp_path/arm
    for stage,rel in enumerate(("B/1/warm","B/1/joint","V/1","Old90/1"),1):
        folder = root/rel
        cfg=t.job.read(folder/"config.json")
        assert cfg["total_views"] == stage and cfg["ln_half"] and cfg["sigma_ms"] == 0
        assert t.job.check(folder,cfg)
        assert (folder/"val_scores.csv").exists()
        if stage>=3:
            assert (folder/"train_scores.csv").exists()
            assert cfg["parameters"] == 578373 + 74496*t.ARMS[arm][0]
        assert not (folder/"test_scores.csv").exists()
