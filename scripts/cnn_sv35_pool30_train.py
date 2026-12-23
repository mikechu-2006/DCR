"""A995 300k matched HA arms. Use the archived anonymous training prefix only."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_train as old
from dcr.cnn_sv35_raster import _nearest

exp, train, job = old.exp, old.train, old.job
ROOT = old.p4.RUN_DIR / 'pool30'
ARMS = {'A': (True, 0), 'B': (False, 10), 'C': (True, 10), 'D': (True, 20)}
# Reference initial random states, before any update on HA/0,1,2.
INITIAL = ('7962aa0cf7bf89c2c1a98be549c6143f719ccae248ccab4eaa45fe69960e08a1',
           '0e4483b7c72fe6eb3b56831fa6a153af057b60eb2cbe0456f293229f4ff434cb',
           '2ca9a8721bbb011b49776695e74fadef24a967d1ad4abc0b3aafb92a8fe46120')


def redistribute(p, events, offset, both, sigma):
    """p is the unpadded half-open 50 Hz view with baseline onset counts."""
    if both:
        starts, _, ends = events.T
        ln = ends >= 0
        if ln.any():
            np.add.at(p, _nearest(starts[ln]+offset)//2, -.5)
            np.add.at(p, _nearest(ends[ln]+offset)//2, .5)
    if sigma:
        radius = 4*sigma//20
        kernel = np.exp(-.5*(np.arange(-radius,radius+1)*20/sigma)**2)
        kernel /= kernel.sum()
        # Divide by the mass remaining at each source before convolving.
        weights = p.astype(np.float64)
        boundary = np.convolve(np.ones(len(p)),kernel)[radius:radius+len(p)]
        p[:] = np.convolve(weights/boundary,kernel)[radius:radius+len(p)]
    if p.min()<0 or abs(p.sum(dtype=np.float64)-len(events)) > 1e-6*len(events):
        raise ValueError('Invalid pooling mass')


class PoolView(exp.aug.RandomView):
    def __init__(self, archive, seed, *, arm):
        super().__init__(archive, seed)
        self.both, self.sigma = ARMS[arm]

    def batch(self, ids):
        x, z, p, lengths = super().batch(ids)
        counts = p.numpy()
        for j,(key,n) in enumerate(zip(ids,lengths.numpy(),strict=True)):
            redistribute(counts[j, :(n+1)//2], self.events(key), self.offset_ms(key),
                         self.both, self.sigma)
        return x,z,p,lengths


def run(arm, seed):
    with patch.object(exp.aug, 'RandomView', partial(PoolView, arm=arm)):
        ctx = old.context(seed)
    x, ids, ref, plan, stats, common = ctx
    stop = ref['steps'][1]
    assert train.plan_digest(plan[:stop]) == old.p4.manifest()['plans'][str(seed)]['sha256']
    common.update(code='HA', variant_pool=arm, ln_half=ARMS[arm][0], sigma_ms=ARMS[arm][1],
                  pool_source=train.digest(__file__), schedule=ref['prefix'])
    ctx = (x, ids, ref, plan[:stop], stats, common)
    with patch.object(exp, 'ROOT', ROOT/arm):
        for stage in ('warm','joint'):
            # Variant A in the old link experiment is plain BT for both stages.
            model, cfg, draws = exp.build(ctx,'A',stage)
            if stage=='warm' and cfg['initial']!=INITIAL[seed]:
                raise ValueError('Unmatched HA initialization')
            assert cfg['objective']=='bt' and cfg['scale']==.4 and cfg['random_mirror'] and cfg['jitter']
            assert cfg['parameters']==(503490 if stage=='warm' else 578274)
            folder=exp.folder_for('A',seed,stage)
            with job.lock(folder):
                if job.check(folder,cfg):
                    continue
                print('Starting',arm,seed,stage,cfg['views'] if 'views' in cfg else cfg['total_views'],
                      cfg['initial'],flush=True)
                train.dump(folder/'config.json',cfg)
                model.to(job.DEVICE)
                opt=train.optimizer_for(model,stage)
                with exp.aug.views(x.cache,draws,cfg), patch.object(job,'finish',exp.finish):
                    job.fit(ctx,model,opt,folder,cfg,draws,include_train=False)
                if not job.check(folder,cfg) or x.cache.step is not None:
                    raise ValueError('Invalid endpoint')
                print('Verified',arm,seed,stage,flush=True)
                del model,opt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('seed',type=int,choices=range(3))
    args=parser.parse_args()
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1.,8*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.arm,args.seed)
