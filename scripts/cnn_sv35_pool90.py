"""Controlled readout ablations for the S24 H60 90-budget endpoint.
Run --queue on the training host with the existing anonymous schedules.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_rf as rf
from scripts import cnn_sv35_front_scales_train as s
from scripts.cnn_sv35_factor_queue import BASE, RESERVED, digest, idle, query, report

NAMES = ('PoolMean', 'PoolTop10')
ROOT = s.ROOT
LOG = ROOT/'logs'
SCRIPT = Path(__file__).resolve()


def weights(r, p, name):
    """Derivative of event mean or top-mass mean. Split boundary ties pro rata."""
    mass = p.sum(-1, keepdim=True)
    if name == 'PoolMean':
        return p/mass
    if name != 'PoolTop10':
        raise ValueError(name)
    target = mass * 0.1
    values, ix = r.masked_fill(p == 0, -torch.inf).sort(descending=True, dim=1)
    cumulative = p.gather(1, ix).cumsum(1)
    edge = values.gather(1, (cumulative < target).sum(1, keepdim=True))
    above = p * (r > edge)
    boundary = p * (r == edge)
    frac = (target-above.sum(1,keepdim=True))/boundary.sum(1,keepdim=True)
    return (above + boundary*frac)/target


def pooling(name):
    def pool(r, p, delta):
        assert delta == .4**2
        r, p = r.float(), p.float()
        with torch.no_grad():
            w = weights(r, p, name)
        # Both scores have the correct ordinary (sub)gradient.
        return (w*r).sum(1), w
    return pool


def definition(name):
    return dict(structure=name, base_structure='H60', pooling=name, attention_radius=1371,
                pre_dilations=[1,2,4,8,16,32],post_dilations=[1,2,4,8,16,32],
                threshold_enabled=False, readout_source=digest(SCRIPT),
                training_driver=digest(Path(s.__file__)))


def run(name, seed, check=False):
    assert name in NAMES
    if not check:
        uuid=os.environ['CUDA_VISIBLE_DEVICES']
        assert uuid.startswith('GPU-') and ',' not in uuid and uuid != RESERVED
        torch.cuda.set_per_process_memory_fraction(
            min(1., 9*2**30/torch.cuda.get_device_properties(0).total_memory))
    with (patch.object(s,'STRUCTURES',NAMES),
          patch.object(s,'PARAMS',dict.fromkeys(NAMES,578373)),
          patch.object(s,'model',lambda _:s.BaseNoSV),
          patch.object(s,'fields',definition),
          patch.object(rf,'square_threshold',pooling(name))):
        s.run(name,seed,check)


def verify(name,seed):
    top=ROOT/name
    paths=[top/'D/A'/str(seed)/stage for stage in ('warm','joint')]
    paths += [top/'D/bt'/str(seed),top/'to90'/str(seed)]
    if not (paths[-1]/'result.json').exists():
        return None
    first=s.job.read(ROOT/'plans/plans.json')['plans'][str(seed)]
    tail=s.job.read(s.TAIL/'plans.json')['plans'][str(seed)]
    plans=[first['digest'],first['joint'],first['extension'],tail['digest']]
    out={}
    prev=None
    for folder,plan,target in zip(paths,plans,(10,30,50,90),strict=True):
        row=s.job.read(folder/'result.json')
        cfg=row['config']
        assert dict(definition(name),seed=seed,plan=plan,target=target,period_rule='C',
            warmup='S24',sampling_arm='L1',objective='bt',ln_half=True,sigma_ms=0).items() <= cfg.items()
        assert cfg.get('parent')==prev
        assert s.job.check(folder,cfg)
        for key in ('val_scores.csv','final.pt'):
            assert digest(folder/key)==row['files'][key]
        prev=row['files']['final.pt']
        out[str(target)]=prev
    return out


def queue():
    os.chdir(BASE.parents[1])
    LOG.mkdir(parents=True,exist_ok=True)
    jobs=[(name,i) for name in NAMES for i in range(3)]
    gpus=[query(str(i),'gpu','uuid') for i in range(3)]
    assert len(set(gpus))==3 and RESERVED not in gpus
    active={}
    waiting=0
    failed=[]
    with (LOG/'pool90.lock').open('a') as queue_lock:
        fcntl.flock(queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report('Pool90',jobs,'idle devices only',gpus)
        while jobs or active:
            for gpu,(proc,job,lock) in list(active.items()):
                if proc.poll() is None:continue
                lock.close()
                del active[gpu]
                if proc.returncode!=0 or not verify(*job):
                    failed.append(job)
                    report('failed',job,proc.returncode)
                else: report('verified',job)
            for gpu in gpus:
                if not jobs:break
                if gpu in active:continue
                lock=(BASE/'backbone/logs'/(gpu+'.lock')).open('a')
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                if not idle(gpu) or int(query(gpu,'gpu','utilization.gpu'))>20:
                    lock.close()
                    continue
                name,seed=jobs.pop(0)
                if verify(name,seed):
                    lock.close()
                    continue
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',
                    MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1',
                    PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
                with (LOG/f'{name}.{seed}.log').open('a') as stream:
                    proc=subprocess.Popen(['nice','-n','5',sys.executable,'-Bu',str(SCRIPT),
                        name,str(seed)],env=env,stdout=stream,stderr=subprocess.STDOUT,
                        pass_fds=(lock.fileno(),))
                active[gpu]=(proc,(name,seed),lock)
                report('started',name,seed,gpu,proc.pid)
            if not active and jobs:
                if waiting%20==0:report('waiting for an idle GPU',jobs)
                waiting+=1
            if jobs or active:time.sleep(30)
        if failed:raise RuntimeError(failed)
        result={f'{name}/{i}':verify(name,i) for name in NAMES for i in range(3)}
        assert all(result.values())
        (LOG/'pool90.verified.json').write_text(json.dumps(result,indent=2))
        report('completed',len(result))


if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('name',choices=NAMES,nargs='?')
    ap.add_argument('seed',type=int,choices=range(3),nargs='?')
    ap.add_argument('--queue', action='store_true')
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    if args.queue:queue()
    else:run(args.name,args.seed,args.check)
