"""Identify visual and control coordinates which agree after summing over a logged path."""
import json
import sys

import numpy as np
import torch

from action_interaction import shared
from action_potential import intervals,predict as native_predict
from episodic_displacement import probe
from log_displacement import views
from method_pilot import HERE,ROOT,model_for,panel
from motion_train import choose


def whiten(x):
    cov=x.T@x
    val,vec=torch.linalg.eigh(cov)
    ridge=.1*val.mean().clamp_min(1e-12)
    return (vec*(val.clamp_min(0)+ridge).rsqrt()[None])@vec.T


def controls(u,off):
    return u.double()+off.repeat(5)


def samples(z,a,off):
    ds,us=intervals(z,controls(a,off))
    origins=torch.stack([z[:,i] for i in range(a.shape[1]) for j in range(i+1,a.shape[1]+1)],1).double()
    weights=torch.tensor([(j-i)**-.5 for i in range(a.shape[1]) for j in range(i+1,a.shape[1]+1)],dtype=ds.dtype)
    return ds,us,origins,weights[None,:,None]


def system(z,u,off,mode):
    dz,ua,orig,w=samples(z,u,off)
    if mode=="wrong":
        ua=ua.roll(1,0)
    free=mode=="unrestricted"
    # A free boundary term makes the two endpoint maps independent.
    x=torch.cat((dz,orig),-1) if free else dz
    x=(x*w).flatten(0,1)
    a=(ua*w).flatten(0,1)
    wx=whiten(x)
    wa=whiten(a)
    cross=wx@x.T@a@wa
    l,s,r=torch.linalg.svd(cross,full_matrices=False)
    d=len(off)
    visual=wx@l[:,:d]
    motor=wa@r[:d].T
    ac=a@motor
    # Per-axis slope matches observed state differences in the training units.
    motor*=((ac*(x@visual)).sum(0)/ac.square().sum(0).clamp_min(1e-14))[None]
    state=visual[:dz.shape[-1]]
    bias=visual[dz.shape[-1]:] if free else torch.zeros_like(state)
    return state,motor,bias,torch.linalg.pinv(state,rtol=1e-7)


def pieces(q,origin,total,sys):
    state,motor,boundary,inv=sys
    residual=total@motor-(q-origin).double()@state-origin.double()@boundary
    return residual[...,None]*inv


def fit_scale(changes,error):
    x=changes.transpose(-1,-2).reshape(-1,changes.shape[-2]).double()
    y=error.flatten().double()
    gram=x.T@x
    b=x.T@y
    alpha=torch.zeros_like(b)
    for _ in range(80):
        for j in range(len(alpha)):
            alpha[j]=(alpha[j]+(b[j]-gram[j]@alpha)/gram[j,j].clamp_min(1e-15)).clamp(0,1)
    return alpha


def path(m,h,raw,off,sys,alpha):
    start=h[:,-1]
    k=h.shape[1]-1
    total=controls(raw[:,k:],off).cumsum(1)
    ac=m.action_encoder(raw)
    ctx=h
    for j in range(k,raw.shape[1]):
        q=m.predict(ctx[:,-3:],ac[:,max(0,j-2):j+1])[:,-1]
        delta=pieces(q,start,total[:,j-k],sys)
        q=q+(alpha@delta).to(q)
        ctx=torch.cat((ctx,q[:,None]),1)
    return ctx[:,k+1:]


@torch.no_grad()
def run(task):
    blocks=[panel(task,ROOT/v/task/"observations.npz") for v in ("prospective","timing","replication")]
    z,u=(torch.cat([v[k] for v in blocks]) for k in (0,1))
    ids=np.concatenate([v[2] for v in blocks])
    m=model_for(task,u.shape[-1]//5)
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        off=torch.as_tensor(f["mean"]/f["sd"]).double()
    sets,plan=views(task,ids)
    held,pre,prev,bank,y,d=shared(task)
    assert set(ids).isdisjoint(held)
    tz,tu,ti=panel(task,HERE/f"fresh-{task}.npz")
    assert set(ti).isdisjoint(ids)
    dx,act,orig,_=samples(tz,tu,off)
    q=native_predict(m,z[:,:1],u,off)
    out={"ids":held,"fresh":ti.tolist(),"other":{k:v[0] for k,v in sets.items()},"seeds":{}}
    for seed in (117,941,2027):
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,cal=order[:80],order[80:]
        row={"train":ids[fit].tolist(),"cal":ids[cal].tolist(),"arms":{}}
        for mode in ("native","integrable","unrestricted","wrong","hold"):
            sys=system(z[fit],u[fit],off,mode)
            if mode=="hold":
                sys=(sys[0],torch.zeros_like(sys[1]),sys[2],sys[3])
            state,motor,boundary,_=sys
            changes=pieces(q[cal],z[cal,:1],controls(u[cal],off).cumsum(1),sys)
            alpha=fit_scale(changes,z[cal,1:]-q[cal]) if mode!="native" else torch.zeros(len(off),dtype=torch.float64)
            ans={"alpha":alpha.tolist()}
            def error_summary(pred,actual):
                return {"error":(pred-actual).square().sum((1,2)).tolist(),"energy":actual.square().sum((1,2)).tolist()}
            ans["logged"]=error_summary(act@motor,dx@state+orig@boundary)
            # The eight controls are executed at each holdout state. Removing each state's
            # mean rules out using the policy's choice of action to identify its origin.
            response=(y-y.mean(1,keepdim=True))@state
            code=controls(bank,off)@motor
            ans["intervened"]=error_summary(code-code.mean(1,keepdim=True),response)
            for name,(_,h,prev,actions,target,dist) in sets.items():
                n,k=actions.shape[:2]
                cmds=torch.cat([prev[:,None].expand(-1,k,-1,-1),actions[:,:,None]],2).flatten(0,1)
                pred=path(m,h[:,:2].repeat_interleave(k,0),cmds,off,sys,alpha)[:,-1].reshape_as(target)
                ans[name]=probe(pred,target,dist)
            s,g,cmd,_,ok,physical=plan
            n,k=cmd.shape[:2]
            pred=path(m,s.repeat_interleave(k,0),cmd.flatten(0,1),off,sys,alpha)[:,-1].reshape(n,k,-1)
            cost=(pred-g).square().mean(-1).numpy()
            ans["plan"]={"distance":choose(cost,physical)[0].tolist(),"success":choose(cost,ok)[0].tolist()}
            est=path(m,tz[:,:1],tu,off,sys,alpha)
            ans["roll_mse"]=(est-tz[:,1:]).square().mean(-1).tolist()
            row["arms"][mode]=ans
        out["seeds"][str(seed)]=row
        (HERE/f"integrable-controls-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
