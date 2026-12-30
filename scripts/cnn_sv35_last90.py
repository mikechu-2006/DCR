"""Matched 12+0 versus 6+6, sharing the exact pre-attention warm checkpoint."""
import os,sys,argparse,time
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_pool90 as pool
from scripts.cnn_sv35_front import Front

s=pool.s
NAME='Last12'
ROOT=s.ROOT
LOG=ROOT/'logs/last12'
SCRIPT=Path(__file__).resolve()


class Last(s.BaseNoSV):
    """Keep all original weights and dilations, call attention after block 12."""
    forward=Front.forward


def fields(name):
    assert name==NAME
    return dict(structure=NAME,pre_dilations=[1,2,4,8,16,32]*2,post_dilations=[],
        attention_radius=1371,front_radius_ms=2580,pooling='square',
        placement_source=pool.digest(SCRIPT),front_source=pool.digest(Path(s.front.__file__)),
        training_driver=pool.digest(Path(s.__file__)))


def prepare(seed):
    early,late=s.s24.prepare(seed)
    # Warm has no attention and is bit-identical across the two arms.
    with patch.object(s.f.exp,'ROOT',ROOT/'D'):
        net,cfg,draws=s.f.exp.build(early,'A','joint')
    assert cfg['parent']==pool.digest(ROOT/'D/A'/str(seed)/'warm/final.pt')
    ref=s.job.read(ROOT/'D/A'/str(seed)/'joint/config.json')
    for k in ('initial','plan','steps','parent','parent_state','parameters','train_rows','schedule'):
        assert cfg[k]==ref[k],k
    assert isinstance(net,Last) and len(net.local.blocks)==12 and net.attention is not None
    cfg.update(fields(NAME))
    late[-1].update(fields(NAME))
    return early,late,net,cfg,draws


def run(seed,check):
    with (patch.object(s.f.exp.base,'NoSV',Last),patch.object(s,'model',lambda _:Last)):
        early,late,net,cfg,draws=prepare(seed)
        print('Verified shared warm and equal starting parameters',seed,cfg['initial'],flush=True)
        if check:return
        path=ROOT/NAME/'D/A'/str(seed)/'joint'
        with s.job.lock(path):
            if not s.job.check(path,cfg):
                s.train.dump(path/'config.json',cfg)
                net.to(s.job.DEVICE)
                opt=s.train.optimizer_for(net,'joint')
                with (s.f.exp.aug.views(early[0].cache,draws,cfg),
                      patch.object(s.job,'finish',s.f.exp.finish)):
                    s.job.fit(early,net,opt,path,cfg,draws,include_train=False)
                del opt
            assert s.job.check(path,cfg)
        del net
        s.extension_stage(NAME,seed,late)
        s.tail_stage(NAME,seed,early,late)


def verify(name,seed):
    end=ROOT/NAME/'to90'/str(seed)
    if not (end/'result.json').exists():return None
    parent=pool.digest(ROOT/'D/A'/str(seed)/'warm/final.pt')
    proof={'10':parent}
    for rel,target in [(f'D/A/{seed}/joint',30),(f'D/bt/{seed}',50),(f'to90/{seed}',90)]:
        path=ROOT/name/rel
        row=s.job.read(path/'result.json')
        cfg=row['config']
        ref=s.job.read(ROOT/rel/'config.json')
        assert dict(fields(name),parent=parent,target=target).items()<=cfg.items()
        for k in ('plan','steps','offset','total_views','parameters','period_rule','sampling_arm',
                  'warmup','ln_half','sigma_ms','seed','train_rows','sources','objective','schedule'):
            assert cfg[k]==ref[k],k
        if target==30:assert cfg['initial']==ref['initial']
        assert s.job.check(path,cfg)
        parent=proof[str(target)]=row['files']['final.pt']
    return proof


if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('name',nargs='?',choices=[NAME])
    ap.add_argument('seed',type=int,choices=range(3),nargs='?')
    ap.add_argument('--queue',action='store_true')
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    if args.queue:
        print('Waiting for the six Pool90 endpoints before requesting idle GPUs',flush=True)
        while not (ROOT/'logs/pool90.verified.json').exists():time.sleep(60)
        with (patch.object(pool,'LOG',LOG),patch.object(pool,'NAMES',(NAME,)),
              patch.object(pool,'SCRIPT',SCRIPT),patch.object(pool,'verify',verify)):
            pool.queue()
    else:
        if not args.check:
            gpu=os.environ['CUDA_VISIBLE_DEVICES']
            assert gpu.startswith('GPU-') and ',' not in gpu and gpu!=pool.RESERVED
            torch.cuda.set_per_process_memory_fraction(
                min(1.,9*2**30/torch.cuda.get_device_properties(0).total_memory))
        run(args.seed,args.check)
