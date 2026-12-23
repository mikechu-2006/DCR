"""Matched per-seed tests and diagnostics for the frozen pooling scan."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_blur_eval as ev


def main():
    summary={}
    for dan in [False,True]:
        val,test=[ev.e.p4.evaluation(split,dan=dan) for split in ('val','test')]
        for arm in ['B','C']:
            _,v=ev.scores(val,arm,int(dan))
            ln,t=ev.scores(test,arm,int(dan))
            key=arm+('_dan' if dan else '_full')
            results=summary[key]={}
            for name in ['H0','H10','H20','T0','T10']:
                nll=[]
                for s in range(3):
                    x=ev.ev.oriented(val,v[name][s])
                    param=ev.fit(x,val.y,val.weight)
                    y=ev.ev.oriented(test,t[name][s])
                    nll.append(float(np.average(ev.predict(y,test.y,param),weights=test.weight)))
                results[name]=nll
                print(key,name,np.round(np.array(nll)-results['H0'],6),flush=True)
            if not dan:
                delta=(t['T0'][:,0]-t['H0'][:,0]).mean(0)
                results['high_ln_delta']=np.quantile(delta[ln>=.5],[.1,.5,.9]).tolist()
                results['no_ln_max']=float(np.abs(delta[ln==0]).max())
                off=[]
                for s in range(3):
                    with np.load(ev.ROOT/f'seed{s}.npz') as f:
                        off.append(f[arm+'_test'][:,:,2:].mean(0))
                results['off_onset']=np.asarray(off).tolist()
    ev.ev.write(ev.ROOT/'seeds.json',summary)


if __name__=='__main__':
    main()
