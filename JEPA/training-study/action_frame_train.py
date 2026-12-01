"""Distill only the orientation of the action responses when vision is replaced by prediction."""
import copy
import json
import sys

import numpy as np
import torch

from action_interaction import grid,shared,evaluate
from log_displacement import views,test
from lost_partial_goal import terminal
from method_pilot import HERE
from trace_offset import assemble


def contrasts(v):
    # Helmert rows sum to zero and are orthonormal.
    k=v.shape[1]
    c=torch.zeros(k-1,k,dtype=v.dtype,device=v.device)
    for j in range(1,k):
        c[j-1,:j]=1/(j*(j+1))**.5
        c[j-1,j]=-j/(j*(j+1))**.5
    return c@v


@torch.no_grad()
def target(p,y,mode):
    # Identical singular coordinates in two factors keep their product equal to the
    # original response. The same ridge-free polar rule is applied to both matrices.
    def polar(x):
        u,s,v=torch.linalg.svd(x.double(),full_matrices=False)
        return (u*s[:,None])@u.transpose(1,2),u@v,s
    s,v,sv=polar(p)
    t,w,sw=polar(y)
    full=(sv[:,-1]>1e-6*sv[:,0])&(sw[:,-1]>1e-6*sw[:,0])
    change={"orientation":s@w,"wrong":s@w,"shape":t@v,"all":t@w}[mode]-p.double()
    if mode=="wrong":
        change=change.roll(1,0)
    return (p+change.to(p)).detach(),full


def responses(m,h,mid,raw,menu):
    b,k=menu.shape[:2]
    act=torch.cat([raw[:,None,:2].expand(-1,k,-1,-1),menu[:,:,None]],2).flatten(0,1)
    ctx=torch.cat([h[:,:2],mid[:,None]],1).repeat_interleave(k,0)
    return contrasts(terminal(m,ctx,m.action_encoder(act),True).reshape(b,k,-1))


def run(task):
    m,x,raw,ids,*_=assemble(task)
    panels,plan=views(task,ids)
    held,pre,prev,bank,y,dist=shared(task)
    assert set(held).isdisjoint(ids)
    layer=m.pred_proj.net[-1]
    init=copy.deepcopy(layer.state_dict())
    out={"test":held,"seeds":{}}
    for seed in (117,941):
        rng=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(ids),generator=rng)[:80]
        fit=torch.arange(len(x)).reshape(-1,3)[order].flatten()
        h=x[fit]
        rawfit=raw[fit]
        ac=m.action_encoder(rawfit).detach()
        batches=[torch.randperm(len(h),generator=rng)[:16] for _ in range(32)]
        # Only commands from fit episodes, shared by all loss controls.
        menu=torch.stack([rawfit[:,2].reshape(80,3,-1).roll(k,0).reshape(len(h),-1) for k in (0,3,11,19)],1)
        row={"train":ids[order].tolist(),"arms":{}}
        for mode in ("two","orientation","shape","all","wrong"):
            layer.load_state_dict(init)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=3e-5,weight_decay=.001)
            valid=0
            for ix in batches:
                z=h[ix]
                a=ac[ix]
                mid=m.predict(z[:,:2],a[:,:2])[:,-1]
                pred=terminal(m,torch.cat([z[:,:2],mid[:,None]],1),a)
                loss=(m.predict(z[:,:3],a)-z[:,1:]).square().mean()+(pred-z[:,3]).square().mean()
                if mode!="two":
                    p=responses(m,z,mid,rawfit[ix],menu[ix])
                    with torch.no_grad():
                        teacher=responses(m,z,z[:,2],rawfit[ix],menu[ix])
                        tgt,keep=target(p,teacher,mode)
                    valid+=int(keep.sum())
                    aux=((p-tgt).square().mean((1,2))*keep).mean()
                    grad=torch.autograd.grad(aux,mid,retain_graph=True)[0].detach()
                    ref=(mid.detach()-z[:,2])*(2/mid.numel())
                    loss=loss+(mid*grad).sum()*(ref.norm()/grad.norm().clamp_min(1e-15))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            layer.requires_grad_(False)
            stats=test(m,m.predict,panels,plan)
            q=grid(m,pre,prev,bank,False)
            stats["physical_grid"]=evaluate(q,y,dist)
            stats["valid"]=valid
            row["arms"][mode]=stats
        out["seeds"][str(seed)]=row
        layer.load_state_dict(init)
        (HERE/f"frame-train-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
