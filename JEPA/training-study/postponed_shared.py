"""Teach both predicted actions the same certified translation and measure transfer through the shared readout."""
import json
import sys
import numpy as np
import torch
from action_moment import collect
from method_pilot import HERE,SEEDS
from postponed_choice import directions,follow,equal_budget
from trace_offset import assemble,evaluate,test_sets


@torch.no_grad()
def run(task,confirm=False):
    m,z,u,ids,H,E,F,R=assemble(task)
    layer=m.pred_proj.net[-1]
    original=layer.weight.clone()
    emb=m.action_encoder(u)
    zero=m.action_encoder(torch.zeros_like(u[:,1:2]))[:,0]
    now,future,v,_=directions(m,z,emb,zero)
    other=collect(m,z[:,:2],torch.stack([emb[:,0],zero],1))
    error=E[:,1]
    transverse=error-now*(error*now).sum(1,keepdim=True)
    axis=torch.nn.functional.normalize(transverse,dim=1,eps=1e-15)
    shift=v*(v*error).sum(1,keepdim=True)
    mirror=2*axis*(shift*axis).sum(1,keepdim=True)-shift
    plus,minus=equal_budget(error,now,future)
    torch.testing.assert_close((error-shift).norm(dim=1),(error-mirror).norm(dim=1),rtol=1e-9,atol=1e-10)
    tests=test_sets(task,set(ids))
    evaluation=tests["natural"]
    if confirm:
        with np.load(HERE/f"segment-validation-branches-{task}.npz") as q:
            evaluation=(q["ids"].tolist(),*(torch.from_numpy(q[k]) for k in ("pre","prefix","branches","end")),q["dist"])
        assert not set(evaluation[0])&(set(ids)|set(tests["natural"][0]))
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    result={"ids":evaluation[0],"splits":{}}
    for seed in SEEDS:
        split=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val=groups[split[:80]].flatten(),groups[split[80:]].flatten()
        weight=2**-.5
        X=torch.cat((H[train].flatten(0,1),F[train,-1],weight*H[train,1],weight*other[train]))
        factual=torch.cat((E[train].flatten(0,1),R[train,-1]))
        eig,U=torch.linalg.eigh(X@X.T)
        left=X.T@U
        cross=F[val,-1]@left
        scale=H[train].square().sum(-1).mean()
        row={"fit":ids[split[:80]].tolist(),"cal":ids[split[80:]].tolist(),"arms":{}}
        for mode,target in (("shared",shift),("mirror",mirror),("zero",torch.zeros_like(shift)),("whole_error",error),
                            ("plus",plus),("minus",minus)):
            y=torch.cat((factual,weight*target[train],weight*target[train]))
            dest=U.T@y
            opts=[]
            for lam in (.01,.1,1.,10.):
                coef=dest/(eig.clamp_min(0)[:,None]+lam*scale)
                move=cross@coef
                beta=((move*R[val,-1]).sum()/move.square().sum().clamp_min(1e-16)).clamp(0,1)
                opts.append((float((beta*move-R[val,-1]).square().mean()),lam,beta))
            _,lam,beta=min(opts,key=lambda t:t[0])
            update=beta*left@(dest/(eig.clamp_min(0)[:,None]+lam*scale))
            left_move,right_move=H[val,1]@update,other[val]@update
            mean=(left_move+right_move)/2
            normal=mean-now[val]*(now[val]*mean).sum(1,keepdim=True)
            info={"common_normal":normal.square().sum(1).tolist(),
                  "total":((left_move.square()+right_move.square()).sum(1)/2).tolist(),
                  "agreement":(mean*shift[val]).sum(1).tolist(),"target":shift[val].square().sum(1).tolist()}
            layer.weight.copy_(original+update.T.float())
            row["arms"][mode]={"follow":follow(m,task,evaluation,confirm),"calibration":info}
            if not confirm:
                row["arms"][mode]["natural"]=evaluate(m,task,{"natural":tests["natural"]})["natural"]
        layer.weight.copy_(original)
        result["splits"][str(seed)]=row
    tag="confirm-" if confirm else ""
    (HERE/f"postponed-shared-{tag}{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1],"--confirm" in sys.argv)
