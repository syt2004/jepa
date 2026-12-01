"""Held-episode nonlinear challenge to an approximately zero feedback correction."""
import json
import sys

import numpy as np
import torch

from feedback_credit import Fit,features,model_errors,windows
from method_pilot import HERE,ROOT,model_for,panel


def action_design(train_h,train_a):
    rng=torch.Generator().manual_seed(24897)
    ha=torch.cat(train_h,1)
    def projection(x,n):
        mu=x.mean(0)
        scale=(x-mu).square().sum(1).mean().sqrt().clamp_min(1e-8)
        W=torch.randn((x.size(1),n),generator=rng,dtype=x.dtype)/scale
        phase=torch.rand(n,generator=rng,dtype=x.dtype)*(2*np.pi)
        return lambda v:2**.5*torch.cos((v-mu)@W+phase)
    phi,psi=projection(train_a,48),projection(ha,48)
    def transform(h,a):
        af=phi(a)
        hf=psi(torch.cat(h,1))
        # RMS balance between linear, nonlinear, and history-dependent blocks.
        strength=(train_a-train_a.mean(0)).square().sum(1).mean().sqrt()/48**.5
        return torch.cat((a,af*strength,hf*af*strength),1)
    return transform


@torch.no_grad()
def study(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=(torch.cat([r[i] for r in parts]) for i in (0,1))
    test,ut,ids=panel(task,HERE/f'fresh-{task}.npz')
    train=np.concatenate([r[2] for r in parts])
    assert set(train).isdisjoint(ids)
    model=model_for(task,u.shape[-1]//5).eval()
    R,rt=model_errors(model,z,u,1).double(),model_errors(model,test,ut,1).double()
    h,a=features(*windows(z,u))
    ht,at=features(*windows(test,ut))
    def estimate(idx,hq,aq):
        hs=[v[idx] for v in h]
        mapping=action_design(hs,a[idx])
        f=Fit(hs,mapping(hs,a[idx]))
        _,innovation=f.mappings(hq,mapping(hq,aq))
        return innovation@(f.left@R[idx])
    ix=torch.arange(len(a)).reshape(-1,3)
    folds=torch.randperm(len(ix),generator=torch.Generator().manual_seed(7061)).tensor_split(4)
    d=torch.zeros_like(R)
    for fold in folds:
        val=ix[fold].flatten()
        tr=ix[~torch.isin(torch.arange(len(ix)),fold)].flatten()
        d[val]=estimate(tr,[v[val] for v in h],a[val])
    scale=float(((R*d).sum()/d.square().sum().clamp_min(1e-16)).clamp(0,1))
    dt=estimate(ix.flatten(),ht,at)
    def mse(v):
        return v.square().reshape(len(ids),3,-1).mean((1,2)).tolist()
    out=dict(train=train.tolist(),test=ids.tolist(),scale=scale,ordinary=mse(rt),unscaled=mse(rt-dt),
             calibrated=mse(rt-scale*dt))
    (HERE/f'feedback-nonlinear-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        study(task)
