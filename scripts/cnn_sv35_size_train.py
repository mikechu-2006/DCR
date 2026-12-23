"""Paired depth and width ablations under the Factor50 D.bt protocol."""
import argparse
from functools import partial
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_factor_train as f, cnn_sv35_lambda_train as lam
from scripts import cnn_sv35_backbone_train as bb, cnn_sv35_opt_width as wide

ROOT = f.p4.RUN_DIR / 'size50'
# H-P6 is the existing Factor50 D.bt control. Only schedule H60 variants.
DIMS = {'P6': (6,64,96), 'P0': (0,64,96), 'P3': (3,64,96),
        'F32': (6,32,96), 'W64': (6,64,64)}
JOBS = ('H-P0','H-P3','H-F32','H-W64')
job, train, exp = f.job, f.train, f.exp


class AfterAttention(nn.Module):
    """ReceptiveCNN dispatches attention just before loop index 6."""
    def forward(self, h, valid):
        return h


class Split(bb.Parallel):
    def __init__(self, conv):
        d, = conv.dilation
        nn.Conv1d.__init__(self,conv.in_channels,conv.out_channels,3,padding=d,dilation=d)
        self.load_state_dict(conv.state_dict())
        self.near = 8


def make(arm, seed, stats, *, name):
    family, variant = name.split('-')
    post, stem, width = DIMS[variant]
    assert family in ('H','A') and arm in ('S','H60')
    net = bb.NoSV(arm, seed, stats)
    local = net.local
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(seed)
        if stem == 32:
            first = nn.Conv1d(20, stem, 5, padding=2)
            local.conv2 = nn.Conv1d(stem, stem, 5, padding=2)
            local.conv3 = nn.Conv1d(stem, width, 5, stride=2, padding=2)
            local.conv1 = nn.Conv1d(15, stem, 5, padding=2)
            local.conv1.weight.zero_()
            local.conv1.weight[:,:12].copy_(first.weight[:,:12])
            local.conv1.bias.copy_(first.bias)
        if width == 64:
            # Advance through original stem draws. Leave conv1 and conv2 identical.
            nn.Conv1d(20,64,5,padding=2)
            nn.Conv1d(64,64,5,padding=2)
            local.conv3 = nn.Conv1d(stem,width,5,padding=2,stride=2)
            local.norm = nn.LayerNorm(width)
            for b,d in zip(local.blocks,net.dilations,strict=True):
                b.norm = nn.LayerNorm(width)
                b.temporal = nn.Conv1d(width,width,3,dilation=d,padding=d)
                b.point = nn.Linear(width,width)
            local.head = nn.Linear(width,1)
            if arm == 'H60':
                torch.default_generator.manual_seed(seed+1)
                net.attention = wide._HiddenAttention(width,net.radius,stats)
        net.dilations = net.dilations[:6+post]
        local.blocks = local.blocks[:6+post]
        if family == 'A':
            for b,d in zip(local.blocks,net.dilations,strict=True):
                if d>=16:
                    b.temporal = Split(b.temporal)
        if post == 0 and arm == 'H60':
            local.blocks.append(AfterAttention())
    return net


def attach(net):
    f_attach(net)
    if net.local.head.in_features != 96:
        with torch.random.fork_rng(devices=[]):
            net.u_head = nn.Linear(net.local.head.in_features,1)
            nn.init.zeros_(net.u_head.weight)
            nn.init.zeros_(net.u_head.bias)


f_attach = f.attach


def narrow_features(net, inputs, ids, device):
    """Factor50 du.features with normalization over the actual hidden width."""
    x, od, p, lengths = inputs.batch(ids)
    p = p.to(device)
    pooled = []

    def capture(_module, args):
        with torch.autocast(device.type, enabled=False):
            weights = p / p.sum(1, keepdim=True)
            pooled.append(torch.bmm(weights.unsqueeze(1),args[0].float()).squeeze(1))

    hook = net.local.head.register_forward_pre_hook(capture)
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
            d = net(x.to(device),od,p,lengths.to(device)).float()
    finally:
        hook.remove()
    h, = pooled
    u = .7 * net.u_head(nn.functional.layer_norm(h,(h.shape[-1],))).squeeze(1).tanh()
    return torch.stack((d,u,torch.zeros_like(d)),1)


def prepare(name, seed):
    x, ids, suffix, tail, stats, cfg = f.context('D',seed)
    ref, draws = lam.checked_plan('L1',seed)
    assert cfg['period_rule']=='C' and cfg['sampling_arm']=='L1'
    assert cfg['train_rows']==f.clean.manifest()['train']==job.read(lam.ROOT/'plans/L1/plans.json')['train']
    assert ref['digest']==suffix['parent']['digest'] and ref['steps']==suffix['parent']['steps']
    assert {i for item in draws for i in item[0]}.issubset(ids['train'])
    post, stem, width = DIMS[name.split('-')[1]]
    cfg.update(size_arm=name, post=post, stem=stem, width=width,
               backbone='H60' if name.startswith('H') else 'A2-160',
               size_sources={Path(k).name:train.digest(k) for k in
                             (__file__,bb.__file__,wide.__file__,lam.__file__)})
    return ((x,ids,ref,draws,stats,dict(cfg,schedule=ref['digest'])),
            (x,ids,suffix,tail,stats,cfg))


def run(name, seed, check=False):
    if name not in JOBS:
        raise ValueError('Only H60 variants are enabled in Size50')
    early, late = prepare(name,seed)
    root = ROOT/name
    with (patch.object(exp.base,'NoSV',partial(make,name=name)),
          patch.object(exp,'ROOT',root), patch.object(f,'attach',attach)):
        for stage in ('warm','joint'):
            net,cfg,draws = exp.build(early,'A',stage)
            if stage=='warm' and name=='A-P6':
                assert cfg['initial']==f.pool.INITIAL[seed]
            print(name, seed, stage, cfg['initial'], cfg['parameters'], cfg['steps'],flush=True)
            if check:
                return
            path=exp.folder_for('A',seed,stage)
            with job.lock(path):
                if job.check(path,cfg):
                    continue
                train.dump(path/'config.json',cfg)
                net.to(job.DEVICE)
                opt=train.optimizer_for(net,stage)
                with exp.aug.views(early[0].cache,draws,cfg), patch.object(job,'finish',exp.finish):
                    job.fit(early,net,opt,path,cfg,draws,include_train=False)
                assert job.check(path,cfg) and early[0].cache.step is None
                del net,opt
        features = narrow_features if name.endswith('W64') else exp.du.features
        with (patch.object(exp.du,'features',features),
              patch.object(f,'parent_folder',lambda a,s:root/'A'/str(seed)/'joint'),
              patch.object(f,'folder',lambda a,s,o:root/'bt'/str(seed)),
              patch.object(f,'context',lambda a,s:late)):
            f.run('D',seed,'bt')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=JOBS)
    parser.add_argument('seed',type=int,choices=range(3))
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    if not args.check:
        uuid=os.environ['CUDA_VISIBLE_DEVICES']
        assert uuid.startswith('GPU-') and ',' not in uuid and uuid!='GPU-a5f4de47-6bdf-21ec-52a4-21da63a566a5'
        torch.cuda.set_per_process_memory_fraction(min(1.,10*2**30/torch.cuda.get_device_properties(0).total_memory))
    run(args.name,args.seed,args.check)
