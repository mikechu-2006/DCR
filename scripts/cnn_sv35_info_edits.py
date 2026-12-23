"""E2. Paired synthetic edits of validation chart excerpts, without outcome labels."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dcr import cnn_p4 as p4, cnn_sv35_raster as raster
from scripts import cnn_sv35_backbone_train as bb

ROOT = p4.RUN_DIR / 'info_phase1/edits'
# First four tap-only validation charts in ID order with 1,200–2,400 notes.
SOURCES = (480594, 928093, 941423, 1836895)
GAPS = (20,40,60,80,100,120,140,160,180,200,240,320,400,480,640,800)
PHASES = (0,10)
ARCHS = ('H60','A2-160')
CONTRASTS = dict(gap=('same','different'), continuity=('continuous','split'),
                 direction=('past','future'), direction_far=('past_far','future_far'))


def templates():
    charts = p4.chart_table().query("split=='val'").loc[list(SOURCES)]
    assert charts.beatmapset_id.is_unique
    for chart, row in charts.iterrows():
        ev = raster._events(p4.history.OSU_DIR / f'{chart}.osu', row.checksum, row.notes)
        assert (ev[:,2] == -1).all()
        # Center the densest 4 s excerpt at a real onset. Outer guards avoid a
        # raster collision when tiles are concatenated. No prediction-based selection.
        starts = ev[:,0]
        candidates = starts[(starts>=2000) & (starts<=starts[-1]-2000)]
        counts = np.searchsorted(starts, candidates+1940)-np.searchsorted(starts, candidates-1939)
        t = candidates[counts.argmax()]
        rel = ev.copy()
        rel[:,0] -= t
        center = rel[np.abs(rel[:,0])<1940]
        # A high density 2 s tile. The low density tile contains every fourth
        # distinct onset and retains all notes of those chords.
        tile = rel[np.abs(rel[:,0])<940]
        unique = np.unique(tile[:,0])
        low = tile[np.isin(tile[:,0], unique[::4])]
        assert len(tile)>len(low)>0
        yield chart, int(t), center, tile, low


def offset(events, ms):
    return events + np.array([ms,0,0], np.int32)


def cases(chart, center, high, low):
    """All event times are relative to the edited center token."""
    for phase in PHASES:
        base = dict(chart=chart, phase_ms=phase)
        # No other notes between the two probe taps. Fixed real background for
        # all gaps and all 16 ordered lane pairs, including the four diagonal pairs.
        bg = center[(center[:,0]<-850) | (center[:,0]>50)]
        for gap in GAPS:
            for first in range(4):
                for last in range(4):
                    pair = np.array([[-gap,first,-1],[0,last,-1]], np.int32)
                    case = dict(base, experiment='gap', gap_ms=gap, first=first, last=last,
                                variant='same' if first==last else 'different')
                    yield case, 2000, np.vstack([bg,pair])
        # Six two-second slots per side. Number from nearest to farthest.
        # Preserve chronological order within every tile even for past vs future.
        close, split, far, none = (0,1,2), (1,3,5), (3,4,5), ()
        for exp, past, future in [('continuity', (close,split), (close,split)),
                                  ('direction', (close,none), (none,close)),
                                  ('direction_far', (far,none), (none,far))]:
            for v, left, right in zip(CONTRASTS[exp], past, future, strict=True):
                parts = [center]
                for sign, full in [(-1,left),(1,right)]:
                    for i in range(6):
                        parts.append(offset(high if i in full else low, sign*(3000+i*2000)))
                # Left-right mirror pair to average out lane orientation.
                for mirror in (0,1):
                    ev = np.vstack(parts)
                    if mirror:
                        ev[:,1] = 3-ev[:,1]
                    yield dict(base, experiment=exp, gap_ms=0, mirror=mirror, variant=v), 15000, ev


def encode(items):
    # Fixed 4 s or 30 s chart with identical valid silent margins per variant.
    half, = {item[1] for item in items}
    length = half//5
    x = np.zeros((len(items),20,length),np.float32)
    p = np.zeros((len(items),length//2),np.float32)
    for i,(label,_,rel) in enumerate(items):
        ev = offset(rel,half)
        assert ev[:,0].min()>=0 and ev[:,0].max()+label['phase_ms']<2*half-10
        raster.rasterize(ev,x[i],p[i],offset=label['phase_ms'])
        assert p[i,half//20]>0 and p[i].sum()==len(ev)
    return torch.from_numpy(x), torch.from_numpy(p), half//20


def load(arch, seed):
    old = bb.old
    path = (old.ROOT if arch=='H60' else bb.ROOT/arch)/'Old90'/str(seed)
    result = old.job.read(path/'result.json')
    ck = torch.load(path/'final.pt',weights_only=True,map_location='cpu')
    sha = old.train.digest(path/'final.pt')
    cfg = ck['config']
    assert sha==result['files']['final.pt'] and cfg==result['config']
    assert cfg.get('backbone','H60')==arch and cfg['seed']==seed and cfg['target']==90
    assert cfg['protocol']==p4.PROTOCOL and cfg['stats']==old.train.digest(bb.exp.base.moments.STATS)
    assert cfg['scale']==.4 and cfg['sv'] is False and cfg['od_input']=='head'
    stats = old.job.read(bb.exp.base.moments.STATS)
    net = bb.NoSV('H60',seed,stats) if arch=='H60' else bb.model('H60',seed,stats,arch=arch)
    bb.exp.attach(net,'B')
    bb.exp.attach(net,'U')
    net.load_state_dict(ck['model'])
    return net.eval().requires_grad_(False), dict(sha=sha, plan=cfg['plan'], schedule=cfg['schedule'])


@torch.inference_mode()
def measure(net, items):
    for half, batch in [(2000,16),(15000,4)]:
        group = [item for item in items if item[1]==half]
        for i in range(0,len(group),batch):
            b = group[i:i+batch]
            x,p,idx = encode(b)
            d,aux = net(x,torch.zeros(len(b)),p,torch.full((len(b),),x.size(-1)),return_details=True)
            r = aux['r'][:,idx]
            assert torch.isfinite(d).all() and torch.isfinite(r).all()
            for (label,_,events),rv,dv in zip(b,r.tolist(),d.tolist(),strict=True):
                yield dict(label,notes=len(events),r=rv,d=dv)


def contrasts(raw):
    keys = ['architecture','seed','experiment','gap_ms','chart','phase_ms']
    rows = []
    for exp,(a,b) in CONTRASTS.items():
        table = raw.loc[raw.experiment==exp].groupby(keys+['variant'])[['r','d','notes']].mean()
        diff = table.xs(a,level='variant')-table.xs(b,level='variant')
        assert np.isfinite(diff.to_numpy()).all() and diff.notes.eq(0).all()
        rows.append(diff[['r','d']].reset_index())
    return pd.concat(rows,ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    meta = dict(source_sha256=bb.old.train.digest(__file__), raster_sha256=bb.old.train.digest(raster.__file__),
                version=torch.__version__, device='cpu', dtype='float32', controls='tap-only, OD z=0, historical Old90',
                phases_ms=PHASES, gaps_ms=GAPS, delta_first_minus_second=CONTRASTS,
                templates={}, models=[], caveat='Paired synthetic responses in raw units, not player outcomes or NLL.')
    items = []
    for chart,t,center,high,low in templates():
        meta['templates'][chart] = dict(anchor_ms=t, center_n=len(center), high_n=len(high), low_n=len(low))
        items.extend(cases(chart,center,high,low))
    rows = []
    start = time.monotonic()
    for seed in range(3):
        for arch in ARCHS:
            net, m = load(arch,seed)
            if arch=='A2-160':
                assert all(m[key]==meta['models'][-1][key] for key in ('plan','schedule'))
            meta['models'].append(dict(architecture=arch,seed=seed,**m))
            results = list(measure(net,items))
            assert len(results)==len(items)
            rows.extend(dict(architecture=arch,seed=seed,**r) for r in results)
            print(arch,seed,len(results),round(time.monotonic()-start,2),flush=True)
    raw = pd.DataFrame(rows)
    paired = contrasts(raw)
    keys = ['architecture','experiment','gap_ms']
    seeds = paired.groupby(keys+['seed'])[['r','d']].mean().reset_index()
    overall = seeds.groupby(keys).agg(r=('r','mean'),r_min=('r','min'),r_max=('r','max'),
                                     d=('d','mean'),d_min=('d','min'),d_max=('d','max')).reset_index()
    for name,data in [('raw',raw),('paired',paired),('seeds',seeds),('mean',overall)]:
        data.to_csv(ROOT/f'{name}.csv',index=False)
    meta.update(summary=overall.to_dict('records'), cases_per_model=len(items))
    (ROOT/'report.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    print(overall.round(5).to_string(index=False))


if __name__=='__main__':
    main()
