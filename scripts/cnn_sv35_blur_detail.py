"""Validation-only small sigma sweep and independent CPU/GPU score checks."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_blur_eval as ev
from scripts.cnn_sv35_blur_local import roots, spread, ROOT

GRID=(0,7,8,9,10,11,12,14,16,20)


def main():
    ds=ev.e.p4.evaluation('val')
    cache=ev.e.p4.history.ChartCache(ev.e.p4.history.CACHE_DIR)
    with np.load(ROOT/'mass.npz') as file:
        counts, offsets = file['counts'], file['offsets']
        lookup = dict(zip(file['ids'],zip(offsets,offsets[1:])))
    rows, shifts, refs = [], [], []
    for s in range(3):
        with np.load(ROOT/f'raw{s}.npz') as raw, np.load(ROOT/f'seed{s}.npz') as old:
            np.testing.assert_array_equal(raw['val_ids'],ds.ids)
            rows.append(raw['B_val'])
            shifts.append(raw['B_val_shift'])
            refs.append(old['B_val'][:,:3,:2])
    out = np.empty((2,3,len(ds.ids),len(GRID),2))
    start=0
    for j,chart in enumerate(ds.ids):
        a,b=lookup[chart]
        head=cache.batch([chart])[2][0,:b-a].numpy().astype(float)
        q=np.stack([spread(p,d) for p in [head,counts[a:b].astype(float)/2] for d in GRID])
        for m,r in enumerate(rows):
            out[:,m,j]=roots(r[start:start+b-a],q).reshape(2,len(GRID),2)+shifts[m][j]
        start+=b-a
    check=out[0][:,:,[0,4,9],:]
    np.testing.assert_allclose(check,refs,rtol=0,atol=6e-6)
    print('max error',np.max(abs(check-refs)),flush=True)
    u=ev.prior.read_scores(ds,.4,False)['B']['ensemble'][1]
    summary={}
    for dan in [False,True]:
        ds=ev.e.p4.evaluation('val',dan=dan)
        folds=ev.cv.family_folds(ds,ev.e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy())
        for t,arm in enumerate(['H','T']):
            for i,sigma in enumerate(GRID):
                pred=np.array([out[t,:,:,i,int(dan)].mean(0),u])
                nll,acc,_=ev.metrics(ds,pred,folds,None)
                key=f'{dan}_{arm}{sigma}'
                summary[key]=[float(np.average(x,weights=ds.weight)) for x in (nll,acc)]
                print(key,summary[key],flush=True)
    ev.ev.write(ROOT/'val_fine.json', summary)


if __name__=='__main__':
    main()
