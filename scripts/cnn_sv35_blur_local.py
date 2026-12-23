"""Read frozen local scores. Change only square-threshold weights, keeping original d shift and u."""
from pathlib import Path
import sys
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]/'runs/cnn_p4_sv35/blur'


def spread(p, sigma):
    if not sigma:
        return p
    sd = sigma/20
    radius = int(np.ceil(4*sd))
    # Total surviving kernel mass at each source. Truncate and renormalize per event.
    k = np.exp(-.5*(np.arange(-radius,radius+1)/sd)**2)
    cdf = np.r_[0., np.cumsum(k/k.sum())]
    i = np.arange(len(p))
    denom = cdf[np.minimum(2*radius+1,radius+len(p)-i)]-cdf[np.maximum(0,radius-i)]
    return gaussian_filter1d(p/denom, sd, radius=radius, mode='constant')


@njit
def roots(r, weights):
    """Scan sorted local scores once. Solve the quadratic on each active set."""
    order = np.argsort(-r)
    result = np.empty((len(weights),2))
    for j,q in enumerate(weights):
        mass = q.sum()
        a,b,c = 0.,0.,0.
        k = 0
        for i in order:
            x = float(r[i])*1.0
            while a > 0 and (a*x-2*b)*x+c >= mass*(.4+.2*k)**2:
                result[j,k] = (b-np.sqrt(max(0., b*b-a*(c-mass*(.4+.2*k)**2))))/a
                k += 1
                if k==2:
                    break
            if k==2:
                break
            a += q[i]
            b += q[i]*x
            c += q[i]*x*x
        while k<2:
            result[j,k]=(b-np.sqrt(max(0., b*b-a*(c-mass*(.4+.2*k)**2))))/a
            k += 1
    return result


def main():
    with np.load(ROOT/'mass.npz') as file:
        counts, offsets = file['counts'], file['offsets']
        lookup = dict(zip(file['ids'],zip(offsets,offsets[1:])))
    for part in ['val','test']:
        rows, shifts, data = [], [], {}
        for s in range(3):
            with np.load(ROOT/f'raw{s}.npz') as raw, np.load(ROOT/f'seed{s}.npz') as old:
                ids, sigma = old[part+'_ids'],old['sigma']
                np.testing.assert_array_equal(ids,raw[part+'_ids'])
                for arm in ['B','C']:
                    assert old[arm+'_sha']==raw[arm+'_sha']
                    key = arm+'_'+part
                    rows.append(raw[key])
                    shifts.append(raw[key+'_shift'])
        data.update(ids=ids,sigma=sigma)
        out = np.empty((6,len(ids),len(sigma),2))
        start = 0
        for n,chart in enumerate(ids):
            a,b = lookup[chart]
            p = counts[a:b].astype(float)/2
            q = np.stack([spread(p,d) for d in sigma])
            if np.max(abs(q.sum(1)-p.sum())) > 1e-7 or q.min()<0:
                raise ValueError('Invalid mass')
            for m,r in enumerate(rows):
                out[m,n] = roots(r[start:start+len(p)],q)+shifts[m][n]
            start += len(p)
            if n%500==0:
                print(part,n,flush=True)
        assert all(len(r)==start for r in rows)
        assert np.isfinite(out).all() and np.all(out[:,:,:,0]>out[:,:,:,1])
        data['both'] = out.reshape(3,2,len(ids),len(sigma),2)
        np.savez_compressed(ROOT/f'both_{part}.npz',**data)


if __name__=='__main__':
    main()
