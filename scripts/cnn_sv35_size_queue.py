"""One queue per training host, one worker per available non-reserved device."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_queue as q
from scripts.cnn_sv35_size_train import JOBS, ROOT, DIMS

LOG=ROOT/'logs'
SCRIPT=q.ROOT/'scripts/cnn_sv35_size_train.py'
PRIOR='9247a5692031840886c054d2e11db4066f7ab84e82b71b476cacfb149f56df7c'


def running():
    # Workers inherit the device lock and can finish across a dispatcher restart.
    result=set()
    for cmd in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if cmd.stat().st_uid!=os.getuid():
                continue
            argv=cmd.read_bytes().rstrip(b'\0').split(b'\0')
        except (ProcessLookupError,FileNotFoundError,PermissionError):
            continue
        if len(argv)>=3 and argv[-3]==os.fsencode(SCRIPT):
            result.add((argv[-2].decode(),int(argv[-1])))
    return result


def check(name,seed):
    assert name in JOBS
    post, stem, width=DIMS[name.split('-')[1]]
    config=dict(size_arm=name,post=post,stem=stem,width=width,seed=seed,objective='bt',
                period_rule='C',sampling_arm='L1',ln_half=True,sigma_ms=0,scale=.4)
    base=ROOT/name
    parent=None
    result={}
    for target,folder in [(10,base/'A'/str(seed)/'warm'),(30,base/'A'/str(seed)/'joint'),
                          (50,base/'bt'/str(seed))]:
        if not (folder/'result.json').exists():
            return None
        row=q.json.loads((folder/'result.json').read_text())
        cfg=row['config']
        assert config.items()<=cfg.items() and cfg['target']==target
        allowed={q.digest(SCRIPT),PRIOR}  # H60 jobs started before the queue was narrowed.
        assert cfg['size_sources'][SCRIPT.name] in allowed
        assert cfg.get('parent')==parent and cfg==q.json.loads((folder/'config.json').read_text())
        for key in ('final.pt','val_scores.csv'):
            assert q.digest(folder/key)==row['files'][key]
        parent=row['files']['final.pt']
        result[str(target)]=parent
    assert cfg['parameters']>0 and row['link'][1]==0
    with (folder/'val_scores.csv').open() as fp:
        scores=list(q.csv.DictReader(fp))
    assert len({r['beatmap_id'] for r in scores})==len(scores)==2053
    assert all(q.math.isfinite(float(r['score'])) and abs(float(r['u']))<=.700001 for r in scores)
    assert any(float(r['u']) for r in scores)
    return result


def run(shard):
    devices,seeds=(([0,1,2],[1,0]) if shard=='main' else ([1,2],[2]))
    uuids=[q.query(str(i),'gpu','uuid') for i in devices]
    assert q.RESERVED not in uuids and len(set(uuids))==len(devices)
    assert all(u.startswith('GPU-') for u in uuids)
    tasks=[(name,s) for s in seeds for name in JOBS]
    done,active,fail={},{},{}
    for t in tasks:
        row=check(*t)
        if row:
            done[t]=row
    q.report(shard,devices,seeds,len(tasks),'verified',len(done))
    locks=q.BASE/'backbone/logs'
    locks.mkdir(exist_ok=True,parents=True)
    while len(done)+len(fail)<len(tasks):
        for gpu,(t,p,lock) in list(active.items()):
            if p.poll() is None:
                continue
            del active[gpu]
            lock.close()
            try:
                if p.returncode:
                    raise RuntimeError(p.returncode)
                row=check(*t)
                assert row
                done[t]=row
                q.report('verified',t,len(done),len(tasks))
            except Exception as e:
                q.report('failed',t,repr(e))
                fail[t]=repr(e)
        live=running()
        for t in tasks:
            if t not in live and t not in done and t not in fail and t not in {v[0] for v in active.values()}:
                if (ROOT/t[0]/'bt'/str(t[1])/'result.json').exists():
                    done[t]=check(*t)
                    assert done[t]
                    q.report('verified existing worker',t)
        for gpu in uuids:
            pending=[t for t in tasks if t not in done and t not in fail and t not in live and
                     t not in {a[0] for a in active.values()}]
            if not pending or gpu in active or len(fail)>=2:
                continue
            lock=(locks/(gpu+'.lock')).open('a')
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                lock.close()
                continue
            if not q.idle(gpu) or int(q.query(gpu,'gpu','utilization.gpu'))>20:
                lock.close()
                continue
            name,seed=t=pending[0]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='2',
                     MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONNOUSERSITE='1',
                     PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            with (LOG/f'{name}.{seed}.log').open('a') as out:
                p=subprocess.Popen(['nice','-n','5',sys.executable,'-Bu',str(SCRIPT),name,str(seed)],
                                   env=env,stdout=out,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            active[gpu]=(t,p,lock)
            q.report('started',name,seed,gpu,p.pid)
        if len(fail)>=2 and not active:
            break
        if len(done)+len(fail)<len(tasks):
            time.sleep(30)
    if fail:
        raise RuntimeError(fail)
    (LOG/f'{shard}.verified.json').write_text(q.json.dumps({f'{n}/{s}':v for (n,s),v in done.items()},indent=2))
    q.report('finished',shard,len(done))


if __name__=='__main__':
    os.umask(0o077)
    os.chdir(q.ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument('shard',choices=('main','second'))
    LOG.mkdir(parents=True,exist_ok=True)
    with (LOG/'queue.lock').open('a') as lock:
        args=parser.parse_args()
        q.report('H60 only',args.shard,JOBS,'waiting for queue lock')
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.shard)
