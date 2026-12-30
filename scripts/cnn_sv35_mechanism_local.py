"""Local only. Frozen H60 endpoint and two anonymised timing probes."""
from pathlib import Path
import sys, os, time, json, hashlib
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_replay_probe as rp
from scripts.cnn_sv35_pool30_train import redistribute
from scripts.cnn_sv35_note_scores import chart
from scripts.cnn_sv35_front_scales_test import build,t
from dcr import cnn_p4 as p4, cnn_sv35_raster as raster
OUT=p4.RUN_DIR/'mechanism27'
TAB=p4.chart_table()
N=256

def align(gate):
    # Recheck the existing personal archive, keep only its primary player.
    archive=Path('osu_mania_replays_2026-12-18.zip')
    rp.OUT=OUT/'A'
    rp.prepare(archive,gate)
    b=Path('replays')
    rows=pd.read_csv(b/'manifest.csv')
    assert rows.player.nunique()==1 and rows.sha256.is_unique
    assert set(rows.sha256)=={p.stem for p in b.glob('*.osr')}
    keep=rows.loc[(rows.mods_json=='[]')&rows['rank'].ne('F')]
    ids=TAB.reset_index().set_index('checksum',verify_integrity=True)
    stats=Counter(total=len(rows),nomod=len(keep))
    data=defaultdict(list)
    cache={}
    names=set()
    for item in keep.itertuples():
        blob=(b/(item.sha256+'.osr')).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==item.sha256 and len(blob)==item.replay_bytes
        key,name,version,mods,counts,frames=rp.replay(blob)
        names.add(name)
        assert mods==0
        if key not in ids.index:continue
        row=ids.loc[key]
        k=int(row.beatmap_id)
        stats['chart_match']+=1
        if k not in cache:
            cache[k]=raster._events(p4.history.OSU_DIR/f'{k}.osu',key,row.notes)
        ev=cache[k]
        if sum(counts)!=len(ev)+(ev[:,2]>=0).sum():
            stats['count_mismatch']+=1
            continue
        hits=rp.presses(frames)
        err=np.full(len(ev),np.nan,np.float32)
        for lane,v in enumerate(hits):
            idx=np.flatnonzero(ev[:,1]==lane)
            err[idx]=rp.pair_keys(ev[idx,0],v,gate)
        data[str(k)].append(err)
        stats['aligned']+=1
        stats['notes']+=len(err)
        stats['matched']+=int(np.isfinite(err).sum())
    assert len(names)==1
    print('B',dict(stats),len(data))
    (OUT/'B').mkdir(exist_ok=True)
    np.savez_compressed(OUT/'B'/f'timing_{gate}.npz',**{k:np.stack(v) for k,v in data.items()})
    (OUT/'B'/f'selection_{gate}.json').write_text(json.dumps(dict(stats,charts=len(data))))

def sample():
    return np.random.default_rng(20261227).choice(sorted(TAB.index[TAB.split=='val']),N,replace=False)

def keys(player,gate=110):
    with np.load(OUT/player/f'timing_{gate}.npz') as f:return set(map(int,f.files))

@torch.inference_mode()
def export():
    torch.set_num_threads(4)
    start=time.time()
    folder=OUT/'scores'
    folder.mkdir(exist_ok=True)
    nets=[]; refs=[]
    for seed in range(3):
        net,src,row=build('H60',seed)
        nets.append(net.eval())
        refs.append(pd.read_csv(src/'val_scores.csv').set_index('beatmap_id').score)
    scale=t.job.read(t.f.exp.base.moments.STATS)['scaler']
    def run(ids):
        for j,row in enumerate(TAB.loc[list(ids)].itertuples()):
            path=folder/f'{row.Index}.npz'
            if path.exists():continue
            (x,z,p,n),ix=chart(row,scale)
            ev=raster._events(p4.history.OSU_DIR/f'{row.Index}.osu',row.checksum,row.notes)
            redistribute(p[0].numpy(),ev,0,True,0)
            assert p.sum()==len(ev)
            rs=[]; ds=[]; active=[]; top=[]
            for net in nets:
                d,info=net(x,z,p,n,return_details=True)
                r=info['r'][0].numpy()
                w=info['w'][0].numpy()
                assert np.isfinite(r).all() and abs(w.sum()-1)<1e-5
                rs.append(r[ix]);ds.append(float(d))
                mass=p[0].numpy()
                active.append(mass[w>0].sum()/len(ev))
                inds=np.flatnonzero(mass>0)
                inds=inds[np.argsort(-r[inds])]
                m=mass[inds]
                portion=np.clip((.1*len(ev)-m.cumsum()+m)/m,0,1)
                top.append(w[inds]@portion)
            diff=np.array(ds)-[v.at[row.Index] for v in refs] if row.split=='val' else np.zeros(3)
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,r=rs,d=ds,diff=diff,active=active,top=top)
            tmp.replace(path)
            if j%15==0: print('scores',len(list(folder.glob('*.npz'))),round(time.time()-start,1),flush=True)
    run(sample()[:16])
    while not (OUT/'B/timing_110.npz').exists():time.sleep(2)
    held=(keys('A')|keys('B'))&set(TAB.index[TAB.split!='train'])
    print('Held',len(held),'union',len(held|set(sample())))
    run(sorted(held))
    run(sample())

if __name__=='__main__':
    os.umask(0o077)
    OUT.mkdir(parents=True,exist_ok=True)
    if sys.argv[1]=='export':export()
    else:align(int(sys.argv[1]))
