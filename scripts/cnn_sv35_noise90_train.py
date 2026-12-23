"""Old50 to C+u, same full draws as Old90. No player records or evaluation labels."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_train as old
from dcr.cnn_history import square_threshold

job, train, exp = old.job, old.train, old.exp
ROOT = old.p4.RUN_DIR/'noise90'


def build(ctx):
    seed = ctx[-1]['seed']
    path = ROOT/'init.json'
    ref = job.read(path)[str(seed)]

    def check_checkpoint(folder, cfg):
        if folder != old.ROOT/'V'/str(seed):
            raise ValueError('Incorrect Old50 folder')
        row = job.read(folder/'result.json')
        return (row['config']==cfg and row['files']['final.pt']==ref['parent']==train.digest(folder/'final.pt'))

    with patch.object(job, 'check', check_checkpoint):
        model, cfg, draws = old.continuation(ctx, 'Old90')
    if (any(ref[k]!=cfg[k] for k in ('parent','seed','plan','schedule')) or
            cfg['retained']!=cfg['total_views'] or not all((i[4]>0).all() for i in draws)
            or sum(len(i[1]) for i in draws)!=ref['pairs'] or cfg['protocol']!=old.p4.PROTOCOL
            or not (.5 <= ref['link'][0] <= 3 and 0 <= ref['link'][1] <= .3)):
        raise ValueError('Plan or model mismatch')
    with torch.no_grad():
        model.link.copy_(model.link.new_tensor(ref['link']))
    cfg.update(budget_arm='C90', variant='C+u', objective='heteroscedastic_noise', ridge=exp.RIDGE['C'],
               noise_source=train.digest(__file__), noise_init=train.digest(path), initial_link=ref['link'],
               initial=job.rf.old.state_digest(model))
    return model,cfg,draws


@contextmanager
def noise_link():
    # Retain joint.step's u, activation replay, weights, clipping and optimizer.
    logits, project = exp.link_logits, exp.project

    def forward(x, variant, link):
        if variant != 'B':
            raise ValueError(variant)
        return logits(x, 'C', link)

    def bound(variant, link):
        if variant != 'B':
            raise ValueError(variant)
        project('C', link)

    with patch.object(exp,'link_logits',forward), patch.object(exp,'project',bound):
        yield


@torch.inference_mode()
def export(ctx, net, seed, folder):
    """Re-read both checkpoints using identical batches. Verify .4 against local archives later."""
    inputs,splits=ctx[:2]
    cache=job.rf.old.Inputs(exp.Notes(),inputs.od)
    refs=job.read(ROOT/'init.json')[str(seed)]
    data=dict(seed=seed)
    for key,source,digest in [('C',folder,job.read(folder/'result.json')['files']['final.pt']),
                              ('B',old.ROOT/'Old90'/str(seed),refs['control'])]:
        if train.digest(source/'final.pt')!=digest:
            raise ValueError('Checkpoint mismatch')
        ck=torch.load(source/'final.pt',map_location='cpu',weights_only=True)
        if ck['config']['plan']!=refs['plan'] or ck['config']['seed']!=seed:
            raise ValueError('Unpaired endpoint')
        data[key+'_model']=digest
        net.load_state_dict(ck['model'])
        net.to(job.DEVICE).eval()
        for part in ('val','test'):
            ids=splits[part]
            rows={}
            for group in train.groups(ids,cache.frames,job.rf.MAX_FRAMES):
                x,z,p,n=cache.batch(group)
                p=p.to(job.DEVICE)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    d,aux=net(x.to(job.DEVICE),z,p,n.to(job.DEVICE),return_details=True)
                d6=square_threshold(aux['r'],p,delta=.6**2)[0]+aux['shift']
                rows.update(zip(group,torch.stack([d,d6],1).cpu().numpy(),strict=True))
            data[part+'_ids']=np.asarray(ids)
            data[key+'_'+part]=np.array([rows[i] for i in ids])
    def save(tmp):
        with tmp.open('wb') as out:
            np.savez_compressed(out,**data)
    train.save_file(folder/'queries.npz',save)
    train.dump(folder/'verified.json',dict(queries=train.digest(folder/'queries.npz')))
    print('Exported both thresholds',seed,flush=True)


def main(seed):
    ctx=old.context(seed)
    folder=ROOT/'C'/str(seed)
    net,cfg,draws=build(ctx)
    with noise_link():
        old.fit(ctx,folder,net,cfg,draws)
    with job.lock(folder):
        export(ctx,net,seed,folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=range(3))
    os.umask(0o077)
    torch.cuda.set_per_process_memory_fraction(min(1.,9*2**30/torch.cuda.get_device_properties(0).total_memory))
    main(parser.parse_args().seed)
