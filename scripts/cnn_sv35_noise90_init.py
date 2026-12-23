"""Initialize C on the Old50 probabilities for the actual 7042 training draws."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_train as old, cnn_sv35_ha50_mixture as mix

ROOT = old.p4.RUN_DIR / 'noise90'


def prepare(seed):
    src = old.ROOT/'V'/str(seed)
    out = old.ROOT/'Old90'/str(seed)
    parent, baseline = [old.job.read(f/'result.json') for f in (src,out)]
    draws = old.exp.schedule.unpack(old.PLAN/f'Old90{seed}.npz')
    cfg = baseline['config']
    assert cfg['protocol'] == old.p4.PROTOCOL and cfg['plan'] == old.train.plan_digest(draws)
    assert cfg['parent'] == old.train.digest(src/'final.pt') == parent['files']['final.pt']
    assert cfg['parent_state'] == parent['state']
    scores = src/'train_scores.csv'
    assert old.train.digest(scores) == parent['files'][scores.name]
    df = pd.read_csv(scores, float_precision='round_trip').set_index('beatmap_id', verify_integrity=True)
    ends = np.concatenate([np.array(ids)[np.stack((ia,ib),1)] for ids,ia,ib,_,_ in draws])
    left,right = df.index.get_indexer(ends.ravel()).reshape(-1,2).T
    assert min(left.min(),right.min()) >= 0
    d,u = df.score.to_numpy(),df.u.to_numpy()
    w = np.concatenate([row[4] for row in draws]).astype(float)
    assert np.all(w>0)
    x = np.abs(d[right]-d[left])/np.sqrt(.5*(np.exp(2*u[right])+np.exp(2*u[left])))
    loga,c = parent['link']
    a = np.exp(loga)
    reverse = expit(-a*x/(1+(a/8+c)*x))
    theta = mix.fit('noise',x,reverse,w)
    p,_ = mix.reverse('noise',x,theta)
    info = dict(seed=seed, source=old.train.digest(__file__), parent=cfg['parent'],
                control=old.train.digest(out/'final.pt'),plan=cfg['plan'], schedule=cfg['schedule'],
                train_scores=old.train.digest(scores), link=theta.tolist(),pairs=len(x),
                mean_abs_diff=float(np.average(abs(p-reverse),weights=w)))
    assert info['control']==baseline['files']['final.pt']
    print(seed,info['pairs'],info['link'],info['mean_abs_diff'],flush=True)
    return info


if __name__ == '__main__':
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True, parents=True)
    old.train.dump(ROOT/'init.json',{str(i):prepare(i) for i in range(3)})
