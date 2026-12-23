"""Validation-only paired link check on capped SV35. Uses no test scores or labels."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_old90_eval as e, cnn_sv35_nocap_val as cv

ROOT = e.p4.RUN_DIR / 'midtrain'


def scores(ds, name, a):
    assert ds.split == 'val'
    outputs = []
    for seed in range(3):
        folder = ROOT/'F'/str(seed) if name=='MidF' else e.folder(name, seed)
        info = e.read(folder/'result.json')
        assert info['files']['val_scores.csv'] == e.sha(folder/'val_scores.csv')
        d,u = e.audit.predictions(folder,ds.ids,'val')
        if a != .4:
            path = e.run.ROOT/f'curve/seed{seed}.npz' if name=='L' else folder/'curve.npz'
            with np.load(path, allow_pickle=False) as data:
                assert str(data['model']) == info['files']['final.pt']
                np.testing.assert_array_equal(ds.ids, data['val_ids'])
                grid = list(data['grid'])
                np.testing.assert_array_equal(d, data['val'][:,2+grid.index(.4)])
                d = data['val'][:,2+grid.index(a)]
        outputs.append((d,u))
    return np.mean(np.asarray(outputs,dtype=float),axis=0)


def main():
    result = dict(protocol=e.p4.PROTOCOL, source=e.sha(__file__), split='val', modes={})
    for key,dan,a,names in [('full04',False,.4,['Old90','L','MidF']),
                            ('dan04',True,.4,['Old90','L','MidF']),
                            ('dan06',True,.6,['L','MidF'])]:
        ds = e.p4.evaluation('val',dan=dan)
        family = e.p4.chart_table().loc[ds.ids].beatmapset_id.to_numpy()
        folds = cv.family_folds(ds,family)
        rows = result['modes'][key] = {}
        for name in names:
            pred = scores(ds,name,a)
            values,params = cv.crossfit(ds,folds,pred,mixture=False)
            diff = e.ev.oriented(ds,pred)
            ref = e.ev.fit_links(diff,ds.y,ds.weight)
            report = rows[name] = dict(calibration=ref,folds=params,groups={})
            gap = np.abs(pred[0,ds.ib]-pred[0,ds.ia])
            for label,mask in [('all',gap>=0),('lt3',gap<3),('ge3',gap>=3)]:
                entry = e.ev.paired(ds,family,mask,values,[('sat','bt'),('noise','sat'),('sat0','sat')],2000)
                report['groups'][label] = entry
            summary = report['groups']['all']
            print(key,name, summary['metrics'],summary['contrasts']['noise-sat'],ref['noise'],flush=True)
    e.ev.write(ROOT/'evaluation/a995_link_val.json',result)


if __name__ == '__main__':
    main()
