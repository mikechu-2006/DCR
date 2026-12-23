"""Test-only chartwise d,u optimization. Output summaries, never fitted chart scores."""
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, triu
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_nocap_oracle as ref

OUT = ref.OUT
e = ref.e


@njit
def kernel(d, u, rho, i, j, w, y):
    var = .5 * np.exp(2*u)
    gd, gu = np.zeros_like(d), np.zeros_like(u)
    total = gr = 0.
    for k in range(len(i)):
        a, b = i[k], j[k]
        v = var[a]+var[b]
        inv = 1/math.sqrt(v)
        x = (d[b]-d[a])*inv
        z = x/(1+rho*abs(x))
        t = math.exp(-abs(z))
        total += w[k]*(math.log1p(t) + ((1-y[k])*z if z>=0 else -y[k]*z))
        p = (1. if z>=0 else t)/(1+t)
        gz = w[k]*(p-y[k])
        gx = gz/(1+rho*abs(x))**2
        gr -= gz*z*abs(z)
        gd[b] += gx*inv
        gd[a] -= gx*inv
        gu[a] -= gx*x*var[a]/v
        gu[b] -= gx*x*var[b]/v
    return total,gd,gu,gr


class Problem:
    def __init__(self, n, a, b, y, w):
        self.n = n
        self.orig = a, b, y, w
        graph = coo_matrix((np.r_[w*y, w*(1-y)], (np.r_[a,b],np.r_[b,a])),shape=(n,n)).tocsr()
        graph.eliminate_zeros()
        _, label = connected_components(graph,directed=True,connection="strong")
        self.sep = label[a] != label[b]
        self.mass = float(w[self.sep].sum()/w.sum())
        both = triu(graph+graph.T,k=1).tocoo()
        keep = label[both.row] == label[both.col]
        i,j = both.row[keep],both.col[keep]
        weight = both.data[keep]
        self.arrays = (i,j,weight/w.sum(),np.asarray(graph[i,j]).ravel()/weight)
        degree = np.bincount(i,weights=weight,minlength=n)+np.bincount(j,weights=weight,minlength=n)
        self.used = degree>0
        self.scale = np.sqrt(np.maximum(degree,.01)/w.sum())
        self.ds, self.us, self.rs = .35*self.scale, .32*self.scale, 1.5

    def fun(self, theta):
        d,u,rho = self.unpack(theta)
        value,gd,gu,gr = kernel(d,u,rho,*self.arrays)
        if rho>0:
            value += self.mass*np.logaddexp(0.,-1/rho)
            gr += self.mass*expit(-1/rho)/rho**2
        return value, np.r_[gd/self.ds,gu/self.us,gr/self.rs]

    def unpack(self, theta):
        return theta[:self.n]/self.ds, theta[self.n:-1]/self.us, theta[-1]/self.rs

    def pack(self,d,u,rho):
        return np.r_[self.ds*d,self.us*u,self.rs*rho]

    def check(self,theta):
        d,u,rho = self.unpack(theta)
        a,b,y,w = self.orig
        inv = np.exp(.5*(np.log(2.)-np.logaddexp(2*u[a],2*u[b])))
        x = (d[b]-d[a])*inv
        z = x/(1+rho*abs(x))
        loss = np.logaddexp(0.,z)-z*y
        loss[self.sep] = np.logaddexp(0.,-1/rho) if rho else 0.
        acc = self.sep | (((1+np.sign(x))/2)==y)
        return float(np.average(loss,weights=w)),float(np.average(acc,weights=w))

    def fit(self,start,du,rho=None,limit=40.):
        # Fix rho=0 for BT. In the F link beta*a is absorbed into d so rho=1/8+c/a.
        lo,hi = (.125,2.125) if rho is None else (rho,rho)
        ub = .7 if du else 0.
        low = self.pack(-limit,-ub,lo)
        high = self.pack(limit,ub,hi)
        def solve(x):
            return minimize(self.fun,x,jac=True,method="L-BFGS-B",bounds=list(zip(low,high)),
                            options=dict(ftol=2e-14,gtol=2e-8,maxiter=3200,maxls=50,maxcor=25))
        opt = solve(start)
        grad = np.max(np.abs(opt.x-np.clip(opt.x-opt.jac,low,high)))
        if not opt.success or grad>2e-6:
            raise RuntimeError((opt.message,opt.fun,grad))
        d,u,r = self.unpack(opt.x)
        nll,acc = self.check(opt.x)
        np.testing.assert_allclose(nll,opt.fun,atol=2e-11,rtol=0)
        return opt.x,dict(nll=nll,acc=acc,rho=float(r),projected=float(grad),steps=opt.nit,
                          u_low=int((u[self.used]<=-.699999).sum()),u_high=int((u[self.used]>=.699999).sum()),
                          d_bound=int((abs(d)>=limit-1e-5).sum()),u_sd=float(u[self.used].std()),max_abs_d=float(abs(d).max()))


def run(protocol,mode):
    data = {"nocap":ref.new,"a995":ref.new.capped}[protocol]
    ds = data.evaluation("test",dan=mode=="dan")
    prev = e.read(OUT/"summary.json")["protocols"][data.PROTOCOL]
    assert prev["manifest"]==e.sha(data.SPLIT_INFO)
    old = prev["test"][mode]
    pr = Problem(len(ds.ids),ds.ia,ds.ib,ds.y,ds.weight)
    assert int(pr.sep.sum())==old["oracle"]["separated_pairs"]
    calibration = old["midtrain_F"]["du_sat"]["calibration"]
    fixed = .125+calibration["c"]/calibration["a"]
    report = dict(protocol=data.PROTOCOL,mode=mode,source=e.sha(__file__),reference=e.sha(OUT/"summary.json"),
                  pairs=len(ds.y),separated_mass=pr.mass,within_charts=int(pr.used.sum()),
                  F=old["midtrain_F"]["du_sat"],fits={})
    def estimate(name, starts, du, rho):
        tries = []
        for origin, start in starts:
            theta, info = pr.fit(start,du,rho)
            info.update(init=origin)
            tries.append((theta,info))
            print(protocol,mode,name,origin,info,flush=True)
        best,record = min(tries,key=lambda x:x[1]["nll"])
        report["fits"][name] = dict(best=record,starts=[t[1] for t in tries])
        return best
    zero = np.zeros(2*pr.n+1)
    bt = estimate("d_bt",[("zero",zero)],False,0.)
    np.testing.assert_allclose(pr.check(bt)[0],old["oracle"]["nll"],rtol=0,atol=1e-9)
    def perturb(base,seed):
        rng = np.random.default_rng(seed)
        d,u,r = pr.unpack(base)
        return pr.pack(d+rng.normal(0,.2,pr.n),rng.uniform(-.45,.45,pr.n),r)
    du = estimate("du_bt",[("bt",bt),("random",perturb(bt,43))],True,0.)
    sat = estimate("d_sat",[("bt",bt)],False,None)
    fixed_fit = estimate("du_sat_fixed",[("du",du),("sat",sat)],True,fixed)
    best_sat = estimate("du_sat",[("fixed",fixed_fit),("sat",sat),("random",perturb(du,72))],True,None)
    # Check the effect of relaxing the within-component numerical guard.
    report["sensitivity"] = {}
    for name,t,rho in [("du_sat",best_sat,None),("du_sat_fixed",fixed_fit,fixed)]:
        _,relaxed = pr.fit(t,True,rho,limit=80.)
        report["sensitivity"][name] = relaxed
    scores = {k:v["best"]["nll"] for k,v in report["fits"].items()}
    assert scores["du_bt"]<=scores["d_bt"]+1e-9
    assert scores["du_sat"]<=min(scores["d_sat"],scores["du_sat_fixed"])+1e-8
    assert scores["du_sat_fixed"]<=report["F"]["nll"]+1e-8
    e.ev.write(OUT/f"du_{protocol}_{mode}.json",report)


if __name__=="__main__":
    run(*sys.argv[1:])
