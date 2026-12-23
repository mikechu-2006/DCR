"""Post-hoc split diagnostic with the same frozen full-validation calibration on both splits."""
import os
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_noise90_eval as ev


def main():
    os.umask(0o077)
    e = ev.e
    fit = e.read(ev.OUT / 'val_fit.json')
    held = e.read(ev.OUT / 'heldout.json')
    assert held['locked'] == e.sha(ev.OUT / 'val_fit.json')
    params = fit['modes']['full04']['params']
    rows = {}
    for split in ('val', 'test'):
        ds = e.p4.evaluation(split, dan=False)
        outputs = ev.read_scores(ds, .4, False)
        gap = np.abs(outputs['B']['ensemble'][0,ds.ib] - outputs['B']['ensemble'][0,ds.ia])
        z = {a:e.ev.predict(e.ev.oriented(ds, v['ensemble']), params[a+'ensemble'])['sat']
             for a,v in outputs.items()}
        nll = {a:np.logaddexp(0.,v)-ds.y*v for a,v in z.items()}
        if split == 'test':
            for a in z:
                ref = held['modes']['full04']['ensemble']['all']['metrics'][a+'_sat']
                np.testing.assert_allclose(np.average(nll[a],weights=ds.weight),ref,atol=1e-10,rtol=0)
        rows[split] = {}
        for name,mask in {'all':gap>=0,'lt3':gap<3,'ge3':gap>=3,'ge6':gap>=6}.items():
            def mean(x):
                return float(np.average(x[mask],weights=ds.weight[mask]))
            r = rows[split][name] = dict(share=float(ds.weight[mask].sum()/ds.weight.sum()),
                                         delta=mean(nll['C']-nll['B']),
                                         flips=mean(np.sign(z['C'])!=np.sign(z['B'])))
            for arm in z:
                r[arm] = dict(nll=mean(nll[arm]), predicted_reverse=mean(expit(-abs(z[arm]))),
                              observed_reverse=mean(np.where(z[arm]>=0,1-ds.y,ds.y)))
            print(split,name,' '.join(f'{v:.7f}' for v in [r['share'],r['delta'],r['flips'],
                  r['B']['nll'],r['C']['nll'],r['B']['observed_reverse'],r['C']['observed_reverse'],
                  r['B']['predicted_reverse'],r['C']['predicted_reverse']]))
    e.ev.write(ev.OUT / 'split_diagnostic.json',rows)


if __name__ == '__main__':
    main()
