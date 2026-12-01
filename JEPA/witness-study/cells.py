"""Goal calibration. One context-conditioned translation, shared across every candidate."""
import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent

def cell_targets(p,g):
    # Minimum Euclidean goal correction subject to the witness beating all the sampled rivals.
    d=p[:,1:]-p[:,:1]
    b=(((p[:,1:]-g[:,None])**2).sum(-1)-((p[:,0]-g)**2).sum(-1)[:,None])/2
    length=d.norm(dim=-1).clamp_min(1e-10); a=d/length[:,:,None]; b=b/length
    lam=torch.zeros_like(b); v=torch.zeros_like(g)
    for _ in range(220):
        for j in range(d.shape[1]):
            old=lam[:,j].clone()
            new=(old+(a[:,j]*v).sum(-1)-b[:,j]).clamp_min(0)
            v-=(new-old)[:,None]*a[:,j];lam[:,j]=new
    return v

def evaluate(task):
    torch.set_num_threads(2);d=ROOT/task;x=np.load(d/'observations.npz')
    p=torch.tensor(x['pred'][:,np.r_[0,32:63]],dtype=torch.float64);g=torch.tensor(x['goal'],dtype=p.dtype);h=torch.tensor(x['start'],dtype=p.dtype)
    f=torch.cat([g,h,g-h],1);v=cell_targets(p,g)
    rows=[]
    for held in np.array_split(np.random.default_rng(912).permutation(len(g)),4):
        tr=np.setdiff1d(np.arange(len(g)),held)
        # Kernel ridge with a fixed scale determined solely on train inputs.
        dd=torch.cdist(f,f[tr]).square()
        kernel=torch.exp(-dd/dd[tr].median().clamp_min(1e-10))
        weight=kernel[held]@torch.linalg.inv(kernel[tr]+.15*torch.eye(len(tr),dtype=p.dtype))
        methods={'base':torch.zeros_like(v[held]),'cell':weight@v[tr],'endpoint':weight@(p[tr,0]-g[tr]),'oracle':v[held]}
        for name,delta in methods.items():
            c=(p[held]-(g[held]+delta)[:,None]).square().sum(-1)
            raw=(p[held,0]-g[held]).square().sum(-1)
            for i,q in enumerate(held):
                gap=float((c[i,0]-c[i,1:].min()).clamp_min(0)/raw[i].clamp_min(1e-9))
                rows.append(dict(q=int(q),name=name,gap=gap,wrong=bool(gap>1e-5),rank=int(1+(c[i,1:]<c[i,0]-1e-5*raw[i]).sum())))
    (d/'cells.json').write_text(json.dumps(rows))
    print(task,[(name,sum(r['wrong'] for r in rows if r['name']==name),round(np.mean([r['gap'] for r in rows if r['name']==name]),3)) for name in methods])
if __name__=='__main__':evaluate(sys.argv[1])
