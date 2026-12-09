
import sys, json, itertools, numpy as np, pandas as pd, torch
from scipy.sparse import csr_matrix
from scipy.optimize import minimize
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from fit_core_readout import fit_beta, pair_arrays
from fit_radius_readout_matrix import MLP, whiten

E_DIR="archive/transfer/newroot/l128/ep05"
UNIT="results/s512l_attention_radius_20261205/matrix_ep05/l128/ep05"
split=pd.read_parquet("data/processed/step1_h4c_fixed180_a995_split.parquet"); split["beatmap_id"]=split["beatmap_id"].astype(np.int64)
def load_emb(p):
    z=np.load(p); return z["ids"].astype(np.int64), z["z"].astype(np.float64)
ids_tr,z_tr=load_emb(E_DIR+"/emb_train.npz"); ids_va,z_va=load_emb(E_DIR+"/emb_val.npz"); ids_te,z_te=load_emb(E_DIR+"/emb_test.npz")
st=np.load(UNIT+"/feature_stats.npz"); mu,sd=st["mu"].astype(np.float64),st["sd"].astype(np.float64)
w_a=np.load(UNIT+"/A/w_A.npy").astype(np.float64)
def norm(z): return (whiten(z)-mu)/sd
Z={"train":norm(z_tr),"val":norm(z_va),"test":norm(z_te)}
BASE={s:Z[s]@w_a for s in Z}
def pairs(ids, sp, cap):
    cmap={int(b):i for i,b in enumerate(ids)}
    sub=split[split.split==sp]; sub=sub[sub.beatmap_id.isin(cmap)].reset_index(drop=True)
    ia,ib,y,w,pp=pair_arrays(sub,cmap,cap if sp=="train" else 0,0)
    n=len(ids); p=len(ia); rows=np.arange(p)
    R=csr_matrix((np.concatenate([-np.ones(p),np.ones(p)]),
                  (np.concatenate([rows,rows]), np.concatenate([ia,ib]))), shape=(p,n))
    return dict(ia=ia,ib=ib,y=y,w=w,pp=pp,R=R,n=n)
P={"train":pairs(ids_tr,"train",2_000_000),"val":pairs(ids_va,"val",0),"test":pairs(ids_te,"test",0)}
def rec_from_scores(s,beta,pr):
    u=beta*(s[pr["ib"]]-s[pr["ia"]]); loss=np.logaddexp(0,u)-pr["y"]*u
    return float((pr["w"]*loss).sum()/pr["w"].sum())
def beta_val(s,pr):
    b,_=fit_beta(s,pr["ia"],pr["ib"],pr["y"],pr["w"]); return float(b)
def fit_linear_bt(F, lam, maxiter=300):
    D=F.shape[1]; y=P["train"]["y"].astype(np.float64); w=P["train"]["w"].astype(np.float64)
    R=P["train"]["R"]; sw=w.sum()
    def f(theta):
        wt=theta[:D]; b=theta[D]; s=F@wt+b; u=R@s; z=np.clip(u,-40,40)
        loss=np.logaddexp(0,z)-y*z; p=1.0/(1.0+np.exp(-z))-y
        rt=R.T@(w*p); g=np.empty(D+1)
        g[:D]=(F.T@rt)/sw + 2*lam*wt; g[D]=(w*p).sum()/sw
        return float((w*loss).sum()/sw + lam*float(wt@wt)), g
    r=minimize(f,np.zeros(D+1),jac=True,method="L-BFGS-B",
               options=dict(maxiter=maxiter,gtol=1e-9,ftol=1e-12))
    return r.x
def eval_models(Fs, base, w, b):
    out={}
    for sp in ("val","test"):
        s=base[sp] + Fs[sp]@w + b if Fs is not None else base[sp]
        out[sp]=s
    return out
def report(name, obtain, lam_grid):
    best=None
    for lam in lam_grid:
        Ftr,Fva,Fte,w,b=obtain(lam)
        sv=BASE["val"]+Fva@w+b if Fva is not None else BASE["val"]
        stt=BASE["test"]+Fte@w+b if Fte is not None else BASE["test"]
        bv=beta_val(sv,P["val"]); rv=rec_from_scores(sv,bv,P["val"]); rt=rec_from_scores(stt,bv,P["test"])
        if best is None or rv<best[0]: best=(rv,lam,rt,bv)
        print("  %s lam %.0e val %.6f test %.6f beta %.4f" % (name,lam,rv,rt,bv))
    print("  %s BEST val %.6f lam %.0e test %.6f beta %.4f" % (name,best[0],best[1],best[2],best[3]))
    return best
print("=== A verify")
sv=BASE["val"]; stt=BASE["test"]; bv=beta_val(sv,P["val"])
print("A val %.6f test %.6f beta %.4f (expect 0.572332 / 0.559890 / 0.9033)" % (
    rec_from_scores(sv,bv,P["val"]), rec_from_scores(stt,bv,P["test"]), bv))

lams=[1e-5,1e-4,1e-3,1e-2]
print("=== quadratic free [z,z^2] (no fixed base)")
def quad_free(lam):
    F={s:np.concatenate([Z[s],Z[s]**2],axis=1) for s in Z}
    th=fit_linear_bt(F["train"],lam); D=F["train"].shape[1]
    return F["train"],F["val"],F["test"],th[:D],th[D]
# report expects base fixed; adapt: base zero
BASE_SAVE=BASE.copy()
for s in BASE: BASE[s]=np.zeros_like(BASE[s])
report("quad_free",quad_free,lams)
BASE.update(BASE_SAVE)

print("=== quadratic residual on A: [z^2]")
def quad_res(lam):
    F={s:Z[s]**2 for s in Z}
    th=fit_linear_bt(F["train"],lam); D=F["train"].shape[1]
    return F["train"],F["val"],F["test"],th[:D],th[D]
report("quad_res",quad_res,lams)

print("=== fixed GELU features on A (128), 8 draws")
res=[]
for draw in range(8):
    torch.manual_seed(draw); m=MLP(512,128)
    W=m.l1.weight.detach().numpy().astype(np.float64); b0=m.l1.bias.detach().numpy().astype(np.float64)
    phi=lambda z: np.maximum(z@W.T+b0,0.0)
    Ftr=phi(Z["train"]); Fva=phi(Z["val"]); Fte=phi(Z["test"])
    mtr=Ftr.mean(0); sdr=Ftr.std(0)+1e-9
    Ftr=(Ftr-mtr)/sdr; Fva=(Fva-mtr)/sdr; Fte=(Fte-mtr)/sdr
    def obtain(lam,Ftr=Ftr,Fva=Fva,Fte=Fte):
        th=fit_linear_bt(Ftr,lam); D=Ftr.shape[1]; return Ftr,Fva,Fte,th[:D],th[D]
    best=report("gelu%d"%draw,obtain,[1e-5,1e-4,1e-3,1e-2])
    res.append((draw,best[0],best[1],best[2]))
print("fixed-GELU test: mean %.6f sd %.6f min %.6f max %.6f" % (
    np.mean([r[3] for r in res]),np.std([r[3] for r in res]),min(r[3] for r in res),max(r[3] for r in res)))

print("=== trained-hidden frozen (B seed1), refit last layer")
h=torch.load(UNIT+"/B/s01/head.pt",map_location="cpu",weights_only=False)["state_dict"]
W=h["f.l1.weight"].numpy().astype(np.float64); b0=h["f.l1.bias"].numpy().astype(np.float64)
phi=lambda z: np.maximum(z@W.T+b0,0.0)
Ftr=phi(Z["train"]); Fva=phi(Z["val"]); Fte=phi(Z["test"])
mtr=Ftr.mean(0); sdr=Ftr.std(0)+1e-9
Ftr=(Ftr-mtr)/sdr; Fva=(Fva-mtr)/sdr; Fte=(Fte-mtr)/sdr
def obtain2(lam):
    th=fit_linear_bt(Ftr,lam); D=Ftr.shape[1]; return Ftr,Fva,Fte,th[:D],th[D]
best=report("trainedhidden_s01",obtain2,lams)
print("orig head1 test 0.545030; refit last layer best test %.6f" % best[2])
