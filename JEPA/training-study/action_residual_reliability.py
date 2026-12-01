"""Estimate a conservative cross-action residual correlation from one outcome per log window."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import branch,training_data
from method_pilot import HERE,model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


@torch.no_grad()
def logged(model,z,u):
    past,residual=[],[]
    for t in range(3):
        p=model.predict(z[:,t:t+3],model.action_encoder(u[:,t:t+3]))
        past.append((p[:,1]-z[:,t+2]).double())
        residual.append((p[:,2]-z[:,t+3]).double())
    return torch.stack(past,1),torch.stack(residual,1)


def fit(x,y):
    x,y=x.flatten(0,1),y.flatten(0,1)
    a,b=x.mean(0),y.mean(0)
    slope=((x-a)*(y-b)).sum()/(x-a).square().sum().clamp_min(1e-20)
    return b-slope*a,slope


def calibrate(x,r):
    perm=torch.randperm(len(x),generator=torch.Generator().manual_seed(73191))
    v=torch.empty_like(r)
    for held,train in ((perm[::2],perm[1::2]),(perm[1::2],perm[::2])):
        intercept,beta=fit(x[train],r[train])
        v[held]=intercept+beta*x[held]
    rate=(2*(r*v).sum()-v.square().sum())/r.square().sum()
    return float(rate.clamp(0,1)),fit(x,r),float(rate)


@torch.no_grad()
def evaluate(model,bank,coef,witness):
    ids,h,pre,cmd,y,_=bank
    n,k=cmd.shape[:2]
    mid=model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
    pred=branch(model,h,pre,cmd,h[:,2]).double()
    r=pred-y
    raw=r.square().mean((1,2))
    dot=((r.sum(1)).square().sum(1)-r.square().sum((1,2)))/(k*(k-1)*r.shape[-1])
    oracle=float(dot.sum()/raw.sum())
    witness_value=witness[0]+witness[1]*(mid-h[:,2]).double()
    # Deliberately score on other actions only. Squared norms of factual and hidden
    # residuals average to the same number after enumerating all ordered pairs.
    alternatives={name:raw-2*s*dot+s*s*raw for name,s in
                  [('calibrated',coef),('half',.5),('full',1.),('oracle',oracle)]}
    alternatives['history_only']=(r-witness_value[:,None]).square().mean((1,2))
    measured_bound=(2*(r*witness_value[:,None]).mean((1,2))-witness_value.square().mean(1))
    return dict(ids=ids,actions=k,optimal_scale=oracle,
                on_panel_lower_bound_iid=float(measured_bound.sum()/raw.sum()),
                vs_student={a:ratios(100*(raw-v).numpy(),raw.numpy()) for a,v in alternatives.items()},
                calibrated_vs_half=ratios(100*(alternatives['half']-alternatives['calibrated']).numpy(),
                                          alternatives['half'].numpy()),
                per_start={'native':raw.tolist(),'cross_dot':dot.tolist()})


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        ids,z,u=training_data(task,set())
        panels=test_sets(task,set(ids))
        model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
        x,r=logged(model,z,u)
        scale,witness,raw=calibrate(x,r)
        out={'fit':ids.tolist(),'scale':scale,'unclipped':raw,'slope':float(witness[1]),
             'panels':{tag:evaluate(model,panels[tag],scale,witness) for tag in ('natural','shared')}}
        (HERE/f'action-residual-reliability-{task}.json').write_text(json.dumps(out,allow_nan=False))
        print(task,round(scale,3),{tag:(round(v['optimal_scale'],3),
                                        {k:round(s[0],2) for k,s in v['vs_student'].items()}) for tag,v in out['panels'].items()},flush=True)
