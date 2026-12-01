"""Measure cancellation when a single return radius combines several observed quantities."""
import json
import sys
import numpy as np
import torch

from action_witness_radius import fit as fit_action
from backcast_radius import backward_fit
from method_pilot import HERE,ROOT,model_for,panel
from protected_response import physical,predict
from witness_switch import pair_metrics


def sweep(p,R,c,radii):
    q=p.clone()
    for j in range(R.shape[1]):
        v=R[:,j]
        gap=q@v+c[:,j]
        amount=gap-gap.clamp(-radii[:,j],radii[:,j])
        q-=amount[:,None]*v[None]/v.square().sum().clamp_min(1e-10)
    return q


def run(task,rotate=False):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([v[j] for v in parts]) for j in (0,1))
    ids=np.concatenate([v[2] for v in parts])
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    groups,h,prev,branch,truth,nxt,end,dist=physical(task,set(ids))
    n,k,d=truth.shape
    real=truth.reshape(-1,d)
    h=h.repeat_interleave(k,0)
    menu=torch.cat((prev.repeat_interleave(k,0),branch.reshape(n*k,1,-1)),1)
    following=torch.cat((menu[:,1:],nxt.repeat_interleave(k,0)),1)
    p=predict(m,h,menu)
    def score(q):
        y=predict(m,torch.cat((h[:,1:],q[:,None]),1),following).reshape(n,k,d)
        row=pair_metrics((y.double()[:,:,None]-end.double()[:,None]).square().mean(-1).numpy(),dist)
        row['middle']=(q-real).square().reshape(n,k,d).mean((1,2)).tolist()
        return row
    result=dict(test=groups,base=score(p),arms={})
    for name in ('state','action','identity'):
        if name=='state':
            R,T,b=backward_fit(z,u)
            c=menu[:,-1]@T+b-h[:,-1]
            train_r=z[:,1:]@R+u@T+b-z[:,:-1]
        elif name=='action':
            R,T,b=fit_action(z,u)
            c=h[:,-1]@T+b-menu[:,-1]
            train_r=z[:,1:]@R+z[:,:-1]@T+b-u
        else:
            R=torch.eye(d)
            c=-h[:,-1]
            train_r=z[:,1:]-z[:,:-1]
        scale=train_r.square().mean((0,1)).sqrt().clamp_min(1e-6)
        rho=(real@R+c).abs()
        largest=(rho/scale).amax(1,keepdim=True)*scale
        perm=(rho/scale).roll(1,1)*scale
        donor=rho.reshape(n,k,-1).roll(1,1).flatten(0,1)
        row={}
        if rotate:
            for seed in (117,941,2027):
                gen=torch.Generator().manual_seed(seed)
                Q=torch.linalg.qr(torch.randn(R.shape[1],R.shape[1],generator=gen)).Q
                RR,cc=R@Q,c@Q
                bound=(real@RR+cc).abs()
                pred=sweep(p,RR,cc,bound)
                assert ((pred-real).square().sum(1)<=(p-real).square().sum(1)+1e-4).all()
                row[str(seed)]=score(pred)
            result['arms'][name]=row
            continue
        for tag,rad in [('component',rho),('maximum',largest),('permuted',perm),('other_action',donor)]:
            q=sweep(p,R,c,rad)
            if tag in ('component','maximum'):
                assert ((q-real).square().sum(1)<=(p-real).square().sum(1)+1e-4).all()
            row[tag]=score(q)
        result['arms'][name]=row
    prefix='backcast-strips-rotation' if rotate else 'backcast-strips'
    (HERE/f'{prefix}-{task}.json').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
    print(task,'strips',flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1],'--rotate' in sys.argv[2:])
