"""Cross-fit Front50 and its archived pre-attention P0 control on validation only."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front_queue as queue, cnn_sv35_size_eval as study

run = queue.run
size = run.size
ev = study.ev
ROOT = run.ROOT
ARMS = ('H-P0', *run.JOBS)
PAIRS = [(a, 'H-P0') for a in run.JOBS] + [
    ('H-S8','H-D8'), ('H-S16','H-D16'), ('H-D16','H-D8'), ('H-S16','H-S8')]


def paths(arm,seed):
    if arm == 'H-P0':
        return (size.ROOT/arm/'A'/str(seed)/'warm',size.ROOT/arm/'A'/str(seed)/'joint',
                size.ROOT/arm/'bt'/str(seed))
    folder = ROOT/arm
    return folder/'A'/str(seed)/'warm',folder/'A'/str(seed)/'joint',folder/'bt'/str(seed)


def audit(arm,seed):
    if arm == 'H-P0':
        return study.audit(arm,seed)
    assert queue.check(arm,seed)
    proof=[]
    parent=None
    for folder,base in zip(paths(arm,seed),paths('H-P0',seed),strict=True):
        row=size.job.read(folder/'result.json')
        cfg=row['config']
        ref=size.job.read(base/'config.json')
        for k in study.MATCH + ('post','width','stem','backbone'):
            assert cfg[k]==ref[k], (arm,seed,k)
        assert cfg.get('parent_state')==parent
        parent=row['state']
        for k,sha in cfg['size_sources'].items():
            local=Path('scripts')/k
            if k=='cnn_sv35_backbone_train.py' and size.train.digest(local)!=sha:
                archive=size.ROOT/'source27'/k
                moved = seed == 0 and arm in ('H-S8','H-D16','H-S16')
                assert seed==2 or moved
                assert row['runtime']['gpu']=='NVIDIA GeForce RTX 3090'
                assert archive.read_bytes()==local.read_bytes().replace(b'\nSEED = 1\n',b'\nSEED = 0\n')
                local=archive
            assert size.train.digest(local)==sha,k
        assert cfg['front_radius_ms']==60+20*sum(run.front.DILATIONS[arm[2:]])
        proof.append(dict(files=row['files'],pairs=cfg['total_views'],params=cfg['parameters'],
                          device=row['runtime']['gpu'],seconds=row['seconds'],plan=cfg['plan'],
                          initial=cfg['initial']))
    net=run.make('H60',seed,dict(mean=[0.]*20,std=[1.]*20),name=arm)
    size.attach(net)
    ck=torch.load(folder/'final.pt',map_location='cpu',weights_only=True)
    assert ck['config']==cfg and sum(p.numel() for p in net.parameters())==cfg['parameters']
    net.load_state_dict(ck['model'])
    assert size.job.rf.old.state_digest(net)==parent
    return proof


def evaluate():
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True,parents=True)
    old=size.job.read(size.ROOT/'validation.json')
    done={(name,s):audit(name,s) for name in ARMS for s in range(3)
          if (paths(name,s)[-1]/'result.json').exists()}
    for s in range(3):
        assert done['H-P0',s]==old['audit'][f'H-P0/{s}']
        for d in (8,16):
            a,b=(done.get((f'H-{v}{d}',s)) for v in 'DS')
            if a and b:
                assert a[0]['initial']==b[0]['initial']
                assert [t['params'] for t in a]==[t['params'] for t in b]
    frames=ev.p4.ChartCache().frames
    records, comparisons=[],[]
    with (patch.multiple(study,ROOT=ROOT,ARMS=ARMS,PAIRS=PAIRS,paths=paths),
          patch.object(ev,'KINDS',('floor',))):
        for mode in ('full','dan'):
            rows,pairs=study.evaluate(mode,done,frames)
            for item in rows:
                if item['arm']=='H-P0':
                    ref,=[r for r in old['scores'] if r['arm']=='H-P0' and r['mode']==mode and r['seed']==item['seed']]
                    np.testing.assert_allclose([item[k] for k in ('nll','acc')],[ref[k] for k in ('nll','acc')],rtol=0,atol=1e-9)
            records.extend(rows)
            comparisons.extend(pairs)
    for key,rows in [('scores',records),('contrasts',comparisons)]:
        if rows:
            size.train.save_file(ROOT/(key+'.csv'),lambda p:pd.DataFrame(rows).to_csv(p,index=False))
    complete=len(done)==3*len(ARMS)
    if complete:
        assert len(comparisons)==4*len(PAIRS)
        # A sync can see the last result before the 3090 queue publishes its
        # expanded manifest. Let the collector retry instead of exiting early.
        manifests = [ROOT/'logs'/f'{host}.verified.json' for host in ('main','second')]
        verified = {key for path in manifests if path.exists() for key in size.job.read(path)}
        if verified != {f'{a}/{s}' for a in run.JOBS for s in range(3)}:
            raise RuntimeError('Waiting for both host manifests to cover all 12 runs')
    size.train.dump(ROOT/'validation.json',dict(split='val',complete=complete,
                 audit={f'{k}/{s}':v for (k,s),v in done.items()},scores=records,contrasts=comparisons))
    print('verified',len(done),'of 15 including P0',flush=True)
    print(pd.DataFrame(records).query("seed=='ensemble'").to_string(index=False),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        evaluate()
