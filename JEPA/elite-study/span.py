"""Held-out action-space test: fit local terminal subspaces without using evaluation plans or goal."""
import csv
import sys
from pathlib import Path
import numpy as np
from storage import CACHE

HERE=Path(__file__).resolve().parent

def axes(x):
    _,vec=np.linalg.eigh(x.T@x)
    return vec[:,::-1].copy()

def scores(z,g,base,u,action):
    delta=z-base
    coord=delta@u
    dist=((coord-(g-base)@u)**2).sum(1)
    exact=((z-g)**2).sum(1)
    k=20
    sel=np.argpartition(dist,k-1)[:k]
    elite=np.argpartition(exact,k-1)[:k]
    centered=z-z.mean(0)
    residual=delta-coord@u.T
    return [1-(residual**2).sum()/max(1.e-12,(centered**2).sum()),
            len(set(sel)&set(elite))/k,
            (exact[dist.argmin()]-exact.min())/max(1.e-12,np.ptp(exact)),
            (exact[sel].mean()-exact[elite].mean())/max(1.e-12,np.ptp(exact))]

def study(task):
    banks=CACHE/task/'banks'
    template=[];cross=[]
    for q in range(8):
        with np.load(banks/f'{q:02d}-00.npz') as d:
            z=d['pred'].astype(float)
        template.append(z-z.mean(0));cross.append(axes(z-z.mean(0)))
    global_basis=axes(np.concatenate(template))
    rows=[]
    for p in sorted(banks.glob('*.npz')):
        q,s=map(int,p.stem.split('-'))
        if q<8:continue
        with np.load(p) as f:
            z=f['pred'].astype(float);g=f['goal'].astype(float);a=f['acts']
        # Item zero is the mean plan; pilots and test are disjoint random candidates.
        pilot=z[1:100];base=pilot.mean(0)
        local=axes(pilot-base)
        for name,u in [('local',local),('global',global_basis),('swapped',cross[q%8])]:
            for d in [4,8,16,32]:
                vals=scores(z[100:],g,base,u[:,:d],a)
                rows.append(dict(query=q,round=s+1,basis=name,d=d,energy=vals[0],recall=vals[1],regret=vals[2],elite_loss=vals[3]))
    with (HERE/task/'span.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(task,[(n, [round(np.mean([r[k] for r in rows if r['basis']==n and r['d']==16]),4) for k in ['energy','recall','regret']]) for n in ['local','global','swapped']])
if __name__=='__main__':
    study(sys.argv[1])
