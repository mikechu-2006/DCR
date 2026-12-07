import numpy as np
from pathlib import Path
R = Path("results/s512l_attention_radius_20261205")
for s in (1, 2):
    for r in ("l128", "l512"):
        p = R / "emb" / r / f"s{s}" / "ep05" / "emb_train.npz"
        z = np.load(p)
        keys = [k for k in z.files if k in ("z", "zmean", "zg")]
        zz = np.asarray(z["z"], np.float64)
        nm = np.linalg.norm(zz, axis=1)
        zc = zz - zz.mean(0, keepdims=True)
        # participation ratio of the covariance spectrum
        sv = np.linalg.svd(zc, compute_uv=False)
        lam = sv ** 2
        pr = (lam.sum() ** 2) / (lam ** 2).sum()
        print(f"s{s} {r}: n={zz.shape[0]} dim={zz.shape[1]} mean_norm={nm.mean():.3f} "
              f"std_norm={nm.std():.3f} mean_abs={np.abs(zz).mean():.4f} "
              f"participation_ratio={pr:.1f}")
