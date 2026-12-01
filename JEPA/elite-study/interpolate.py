"""Deployable pilot interpolation and exact shortlist rescoring, with no latent-input oracle."""
import csv
import sys
from pathlib import Path
import numpy as np
from storage import CACHE

HERE=Path(__file__).resolve().parent

def shortlist(actions, pilot_z, goal):
    # Keep the native standardized action units. Center and rescale by the population
    # to condition ridge even when CEM contracts far into its later iterations.
    n=len(pilot_z)
    a=actions.reshape(len(actions),-1).astype(float)
    a=(a-a.mean(0))/a.std(0).clip(1e-5)
    # First- and second-order polynomial kernel, fit once across the common history.
    kernel=(1+a@a[:n].T/a.shape[1])**2
    ridge=kernel[:n]+.05*np.eye(n)
    avg=pilot_z.mean(0)
    pred=kernel@np.linalg.solve(ridge,pilot_z-avg)+avg
    d=((pred[n:]-goal)**2).sum(1)
    return n+np.argsort(d,kind='stable')[:96]

def test(task):
    rows=[]
    for path in sorted((CACHE/task/'banks').glob('*.npz')):
        q,s=map(int,path.stem.split('-'))
        if q<8:continue
        with np.load(path) as f:
            z=f['pred'].astype(float);g=f['goal'];a=f['acts']
        n=64
        pool=np.r_[np.arange(n),shortlist(a,z[:n],g)]
        full=((z-g)**2).sum(1)
        chosen=pool[full[pool].argsort()[:30]]
        truth=full.argsort()[:30]
        rows.append(dict(query=q,round=s+1,recall=len(set(truth)&set(chosen))/30,
                         regret=(full[chosen].mean()-full[truth].mean())/max(1e-12,np.ptp(full))))
    with (HERE/task/'interpolation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(task,len(rows),np.mean([r['recall'] for r in rows]),np.mean([r['regret'] for r in rows]))
if __name__=='__main__':
    test(sys.argv[1])
