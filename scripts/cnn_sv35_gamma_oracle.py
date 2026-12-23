"""Post-hoc test fit of global link and ranking coefficients for frozen F. No chart export."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_midtrain_gamma as gamma

e, ref = gamma.e, gamma.ref


def fit(sample, original, free):
    assert sample.ds.split == "test"
    p = original["calibration"]
    slope, rho = p["a"]*p["beta"], .125+p["c"]/p["a"]
    y, w = sample.ds.y, sample.w/sample.w.sum()

    def objective(par):
        a,b,r = par
        x = a*sample.base+b*sample.corr
        inv = 1/(1+r*abs(x))
        z = x*inv
        loss = w @ (np.logaddexp(0.,z)-y*z)
        g = w*(expit(z)-y)
        gx = g*inv**2
        return loss,np.array([gx@sample.base,gx@sample.corr,-g@(z*abs(z))])

    def solve(x):
        return minimize(objective,x,method="L-BFGS-B",jac=True,
            bounds=[(1e-6,None),(None,None) if free else (0.,0.),(.125,2.125)],
            options=dict(maxls=50,gtol=1e-10,ftol=1e-14))
    initial = [slope,0.,rho]
    np.testing.assert_allclose(objective(initial)[0],original["nll"],atol=1e-10,rtol=0)
    attempts = [solve(initial),solve([1.5*slope, .35*slope if free else 0.,.2])]
    assert all(t.success for t in attempts)
    np.testing.assert_allclose(attempts[0].fun,attempts[1].fun,atol=1e-9,rtol=0)
    opt = min(attempts,key=lambda x:x.fun)
    a,b,r = opt.x
    acc = w @ (((np.sign(sample.base+(b/a)*sample.corr)+1)/2)==y)
    return dict(nll=opt.fun,acc=acc,gamma=b/a,rho=r,slope=a)


if __name__=="__main__":
    summary = ref.OUT/"summary.json"
    previous = e.read(summary)["protocols"]
    result = dict(reference=e.sha(summary),source=e.sha(__file__),scope="test_only",rows={})
    for data in (ref.new.capped,ref.new):
        rows = result["rows"][data.PROTOCOL] = {}
        for mode in ("full","dan"):
            s = gamma.sample(data,"test",mode)
            original = previous[data.PROTOCOL]["test"][mode]["midtrain_F"]["du_sat"]
            row = rows[mode] = {k:fit(s,original,k=="linear") for k in ("scale","linear")}
            assert row["linear"]["nll"]<=row["scale"]["nll"]+1e-10
            print(data.PROTOCOL,mode,row,flush=True)
    e.ev.write(ref.OUT/"gamma_oracle.json",result)
