"""Estimate an unexecuted action's residual from its response to observed history errors."""
import json
import sys
from itertools import permutations

import numpy as np
import torch

from action_moment import collect
from decision_path import shared,native_bank,model_for,HERE
from forecast_rotation import training_data


def endpoints(m,h,pre,options,mid):
    n,k=options.shape[:2]
    actions=torch.cat((pre[:,None].expand(-1,k,-1,-1),options[:,:,None]),2).flatten(0,1)
    ctx=torch.cat((h[:,:2],mid[:,None]),1).repeat_interleave(k,0)
    features=collect(m,ctx,m.action_encoder(actions))
    return m.pred_proj.net[-1](features.float()).reshape(n,k,-1).double()


def prior(m,z,u):
    p=m.predict(z[:,:2],m.action_encoder(u[:,:2]))[:,-1]
    error=(z[:,2]-p).double()
    _,scale,axes=torch.linalg.svd(error,full_matrices=False)
    axes=(axes[:8]*scale[:8,None]/len(error)**.5).float()
    one=m.predict(z[:,:3],m.action_encoder(u[:,:3]))[:,-1]
    # Isotropic per-coordinate observation variance estimated on the original logs.
    noise=float((one-z[:,3]).square().mean())
    return axes,noise


def coefficients(basis,residual,noise):
    kernel=basis@basis.transpose(-1,-2)
    rhs=(basis@residual[...,None]).squeeze(-1)
    kernel.diagonal(dim1=-2,dim2=-1).add_(noise)
    return torch.linalg.solve(kernel,rhs[...,None]).squeeze(-1)


@torch.no_grad()
def evaluate(m,bank,axes,noise,independent=None,constant=None):
    ids,h,pre,actions,y,phys=bank
    mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    p=endpoints(m,h,pre,actions,mid)
    residual=y.double()-p
    # One-sigma antithetic secants for the same eight changes of history under each action.
    basis=torch.stack([(endpoints(m,h,pre,actions,mid+v)-endpoints(m,h,pre,actions,mid-v))*.5
                       for v in axes],2)
    w=coefficients(basis,residual,noise)
    k=actions.shape[1]
    a,b=np.array(list(permutations(range(k),2))).T
    gs=np.array([[g for g in range(k) if g not in (i,j)] for i,j in zip(a,b)])
    true_gap=phys[:,a[:,None],gs]-phys[:,b[:,None],gs]
    diameter=np.ptp(phys,axis=(1,2))[:,None,None]
    mask=(np.abs(true_gap)>.01*diameter)&(diameter>1e-10)
    n=torch.arange(len(ids))[:,None,None]
    def apply(ws,mat):
        return (ws[:,a,:,None]*mat[:,b]).sum(2)
    transfer=apply(w,basis)
    slope=(basis@residual[...,None]).squeeze(-1)
    unit=slope/slope.norm(dim=-1,keepdim=True).clamp_min(1e-15)
    factual_response=(unit[...,None]*basis).sum(2)
    gain=(factual_response*residual).sum(-1)/(factual_response.square().sum(-1)+noise)
    arms=dict(one=torch.zeros_like(transfer),carry=residual[:,a],shared=transfer,
              wrong=apply(w,basis.roll(1,2)),same_action=(w[:,a,:,None]*basis[:,a]).sum(2),
              one_direction=apply(unit*gain[...,None],basis))
    arms['matched_carry']=residual[:,a]*(transfer.norm(dim=-1,keepdim=True)/
                                         residual[:,a].norm(dim=-1,keepdim=True).clamp_min(1e-15))
    if constant is not None:
        arms['constant_carry']=constant*residual[:,a]
    if independent is not None:
        bias=independent(p)
        left=residual-bias
        w_centered=coefficients(basis,left,noise)
        arms.update(log_bias=bias[:,b],bias_shared=bias[:,b]+apply(w_centered,basis),
                    bias_carry=bias[:,b]+left[:,a])
    if h.shape[1]>=3:
        teacher=endpoints(m,h,pre,actions,h[:,2])-p
        conditional=coefficients(basis,residual-teacher,noise)
        scalar=(residual*teacher).sum(-1)/(teacher.square().sum(-1)+noise)
        arms.update(teacher=teacher[:,b],scalar=scalar[:,a,None]*teacher[:,b],
                    conditional=teacher[:,b]+apply(conditional,basis))
    result={}
    for key,v in arms.items():
        pa=p[:,a]+.5*residual[:,a]
        pb=p[:,b]+.5*v
        gaps=(pa.square().mean(-1)-pb.square().mean(-1))[:,:,None]-2*((pa-pb)@y.double().transpose(1,2))/p.shape[-1]
        chosen=gaps[n,torch.arange(len(a))[None,:,None],gs].numpy()
        result[key]=dict(hits=(((1+np.sign(chosen)*np.sign(true_gap))/2*mask).sum((1,2))).tolist(),
                         error=(residual[:,b]-.5*v).square().mean((1,2)).tolist(),
                         full_error=(residual[:,b]-v).square().mean((1,2)).tolist(),
                         dot=(v*residual[:,b]).mean((1,2)).tolist(),energy=v.square().mean((1,2)).tolist())
    return dict(ids=ids,count=mask.sum((1,2)).tolist(),arms=result)


@torch.no_grad()
def run(task):
    banks={'eight':shared(task),'twelve':native_bank(task)}
    exclude=set().union(*(set(b[0]) for b in banks.values()))
    ids,z,u=training_data(task,exclude)
    model=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    axes,noise=prior(model,z,u)
    mid=model.predict(z[:,:2],model.action_encoder(u[:,:2]))[:,-1]
    base=endpoints(model,z,u[:,:2],u[:,2:3],mid)[:,0]
    err=z[:,3].double()-base
    # One independent prediction/target pair per log. Kernel scale and diagonal
    # regularization depend only on those logs and never on the fork observations.
    scale=torch.pdist(base).square().median().clamp_min(1e-15)
    kernel=lambda x:(-torch.cdist(x,base).square()/scale).exp()
    gram=kernel(base)
    gram.diagonal().add_(1.)
    coef=torch.linalg.solve(gram,err-err.mean(0))
    def independent(x):
        return kernel(x)@coef+err.mean(0)
    # Estimate a single equal-energy shrink factor solely on separate one-action logs.
    actions=torch.stack((u[:,2],u[:,2].roll(1,0)),1)
    responses=torch.stack([(endpoints(model,z,u[:,:2],actions,mid+x)-endpoints(model,z,u[:,:2],actions,mid-x))*.5
                           for x in axes],2)
    direction=coefficients(responses[:,0],err,noise)
    movement=(direction[:,:,None]*responses[:,1]).sum(1)
    constant=float(movement.norm()/err.norm())
    panels={k:evaluate(model,b,axes,noise,independent,constant) for k,b in banks.items()}
    out=dict(fit=ids.tolist(),noise=noise,constant=constant,panels=panels)
    (HERE/f'history-response-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
