"""Charge a new command only for error unexplained by the preceding observed prefix."""
import json
import sys
import numpy as np
import torch
from trace_offset import assemble,evaluate,test_sets
from transport_offset import inherited
from method_pilot import HERE,SEEDS


@torch.no_grad()
def run(task):
    m,x,u,ids,H,E,F,R=assemble(task)
    head=m.pred_proj.net[-1]
    initial=head.weight.clone()
    T=inherited(m.predict,x,m.action_encoder(u),head(F.float())).double()
    c=((R[:,1]*T[:,1]).sum(1)/T[:,1].square().sum(1).clamp_min(1e-20)).clamp(0,1)
    sets=test_sets(task,set(ids))
    out={"ids":{k:v[0] for k,v in sets.items()},"splits":{}}
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    for seed in SEEDS:
        p=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        fit,val=groups[p[:80]].flatten(),groups[p[80:]].flatten()
        # Include the standard anchor loss, and the same single three-step endpoint in each arm.
        X=torch.cat([H[fit].flatten(0,1),F[fit,2]],0)
        gram=X@X.T
        eig,U=torch.linalg.eigh(gram)
        eig=eig.clamp_min(0)
        scale=H[fit].square().sum(-1).mean()
        left=X.T@U
        cal=F[val,2]@left
        weights={"ordinary":torch.zeros_like(c[fit]),"one":torch.ones_like(c[fit]),
            "prefix":c[fit],"wrong":c[fit].roll(3),"constant":torch.ones_like(c[fit])*c[fit].mean(),
            "opposite":-c[fit]}
        row={"fit":ids[p[:80]].tolist(),"cal":ids[p[80:]].tolist(),"train_scale":float(c[fit].mean()),"arms":{},"penalties":{}}
        updates={}
        for mode,coeff in weights.items():
            y=R[fit,2]-coeff[:,None]*T[fit,2]
            target=U.T@torch.cat([E[fit].flatten(0,1),y],0)
            opts=[]
            for lam in (.01,.1,1.,10.):
                scaled=target/(eig[:,None]+lam*scale)
                mov=cal@scaled
                amp=((mov*R[val,2]).sum()/mov.square().sum().clamp_min(1e-20)).clamp(0,1)
                opts.append((float((amp*mov-R[val,2]).square().mean()),lam,float(amp)))
            _,lam,amp=min(opts)
            updates[mode]=amp*left@(target/(eig[:,None]+lam*scale))
            row["penalties"][mode]=[lam,amp,float(updates[mode].norm())]
        ordinary=updates["ordinary"]
        updates["matched"]=ordinary*(updates["prefix"].norm()/ordinary.norm().clamp_min(1e-20))
        for key,delta in updates.items():
            head.weight.copy_(initial+delta.T.float())
            row["arms"][key]=evaluate(m,task,sets)
        head.weight.copy_(initial)
        out["splits"][str(seed)]=row
    (HERE/f"prefix-attribution-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1])
