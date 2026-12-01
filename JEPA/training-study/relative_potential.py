"""Learn shared action displacements relative to LeWM's passive trajectory from the same history."""
import json
import sys

import numpy as np
import torch

from action_potential import predict as roll
from integrable_controls import controls,whiten
from log_displacement import views
from method_pilot import HERE,ROOT,model_for,panel
from potential_jepa import forecasts
from motion_train import choose
from witness_switch import pair_metrics


def cca(x,a,d):
    wx,wa=whiten(x),whiten(a)
    left,_,right=torch.linalg.svd(wx@x.T@a@wa,full_matrices=False)
    w,v=wx@left[:,:d],wa@right[:d].T
    av=a@v
    v*=((av*(x@w)).sum(0)/av.square().sum(0).clamp_min(1e-12))[None]
    return w,v


@torch.no_grad()
def run(task):
    blocks=[panel(task,ROOT/v/task/"observations.npz") for v in ("prospective","timing","replication")]
    z,u=(torch.cat([b[k] for b in blocks]) for k in (0,1))
    ids=np.concatenate([b[2] for b in blocks])
    m=model_for(task,u.shape[-1]//5)
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        off=torch.tensor(f["mean"]/f["sd"]).double()
    sets,plan=views(task,ids)
    cases=forecasts(m,sets,plan,off)
    zero=-off.repeat(5).float()
    # Start with up to two real history frames. All already executed controls are factual.
    starts=[];ends=[];acts=[];passive=[];weights=[]
    for i in range(5):
        history=z[:,max(0,i-1):i+1]
        prior=u[:,max(0,i-1):i]
        n=5-i
        neutral=torch.cat([prior,zero.expand(len(z),n,-1)],1)
        ref=roll(m,history,neutral,off)
        for j in range(1,n+1):
            starts.append(z[:,i])
            ends.append(z[:,i+j])
            passive.append(ref[:,j-1])
            acts.append(controls(u[:,i:i+j],off).sum(1))
            weights.append(j**-.5)
    origin,y,p,commands=(torch.stack(v,1).double() for v in (starts,ends,passive,acts))
    weights=torch.tensor(weights,dtype=torch.float64)[None,:,None]
    references={}
    for tag,case in cases.items():
        if tag=="plan":
            s,_,raw,*_=plan
            raw=zero.expand(len(s),raw.shape[2],-1)
        else:
            _,h,prev,act,_,_=sets[tag]
            s=h[:,:2]
            raw=torch.cat((prev[:,:1],zero.expand(len(h),2,-1)),1)
        references[tag]=roll(m,s,raw,off)[:,-1].double()
    out={"test":{k:v[0] for k,v in cases.items()},"seeds":{}}
    for seed in (117,941,2027):
        order=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
        fit=order[:80]
        row={"train":ids[fit].tolist(),"arms":{}}
        for mode in ("anchored","free","wrong"):
            base=origin if mode=="anchored" else p
            truth=((y-base)*weights)[fit].flatten(0,1)
            cmd=(commands*weights)[fit]
            if mode=="wrong":
                cmd=cmd.roll(1,0)
            w,v=cca(truth,cmd.flatten(0,1),len(off))
            sd=(z[fit].double()@w).std((0,1)).clamp_min(1e-8)
            w=w/sd;v=v/sd
            dz=(z[fit,1:]-z[fit,:-1]).double()
            scale=dz.square().sum()/(dz@w).square().sum().clamp_min(1e-12)
            stats={}
            for tag,(_,h,a,q,g,d) in cases.items():
                h,q,g=h.double(),q.double(),g.double()
                ref=references[tag]
                anchor=h if mode=="anchored" else ref
                goal=g@w
                shift=a.sum(2)@v
                current=anchor[:,None]@w+shift
                original=(q[:,:,None]-g[:,None]).square().sum(-1)
                estimates={"native":None,"projected":q@w,"summed":current,
                           "wrong_plan":anchor[:,None]@w+shift.roll(1,1),
                           "other_origin":h[:,None]@w+shift if mode!="anchored" else ref[:,None]@w+shift}
                rr={}
                for key,x in estimates.items():
                    cost=original if x is None else original+scale*(x[:,:,None]-goal[:,None]).square().sum(-1)
                    if tag=="plan":
                        c=cost[:,:,0].numpy()
                        rr[key]={"distance":choose(c,d[1])[0].tolist(),"success":choose(c,d[0])[0].tolist()}
                    else:
                        rr[key]=pair_metrics(cost.numpy(),d)
                stats[tag]=rr
            row["arms"][mode]=stats
        out["seeds"][str(seed)]=row
    (HERE/f"relative-potential-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
