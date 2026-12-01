"""Check whether three observed goals identify useful earlier prediction errors."""
import json
import sys
from itertools import permutations

import numpy as np
import torch

from method_pilot import HERE,SEEDS
from switch_training import score
from trace_offset import assemble,test_sets


def penalties(pred, targets):
    # Subtracting any common translation from all three forecasts leaves every gap invariant.
    truth=targets.detach()
    perms=torch.tensor(list(permutations(range(3))),device=pred.device)
    goals=truth[:,perms]
    shifts=goals-truth[:,None]
    # C(identity)-C(permutation) = 2 sum_i pred_i . (y_perm(i)-y_i).
    gap=2*((pred-pred.mean(1,keepdim=True))[:,None]*shifts).mean((2,3))
    required=.5*shifts.square().mean((2,3))
    pair=(perms!=torch.arange(3,device=pred.device)).sum(1)<=2
    return gap+required,pair


def objective(pred,truth,mode):
    vals,pair=penalties(pred,truth)
    if mode=="pair":
        vals=vals[:,pair]
    return vals.max(1).values.mean()


def run(task):
    with torch.no_grad():
        m,z,u,ids,H,E,F,R=assemble(task)
        w=m.pred_proj.net[-1].weight
        old=w.clone()
        forecast=z[:,1:].double()-R
        targets=z[:,1:].double()
        vals,pair=penalties(forecast,targets)
        harder=vals.max(1).values>vals[:,pair].max(1).values+1e-8
        unique=harder & (vals[:,pair].max(1).values<=1e-8)
        exact,_=penalties(targets,targets)
        assert exact.max()<1e-8
        sample_shift=torch.arange(1,4,dtype=torch.float64).view(3,1,1)
        same,_=penalties(forecast[:3]+sample_shift,targets[:3])
        torch.testing.assert_close(same,vals[:3])
        panel=test_sets(task,set(ids))["natural"]
        panels={"primary":panel}
        if task=="cube":
            with np.load(HERE/"segment-validation-branches-cube.npz") as d:
                panels["confirmation"]=(d["ids"].tolist(),*(torch.from_numpy(d[k]) for k in ("pre","prefix","branches","end")),d["dist"])
        assert all(not set(p[0])&set(ids) for p in panels.values())
    geom={"windows":len(z),"cycle_stronger":int(harder.sum()),"pair_satisfied_cycle_violated":int(unique.sum())}
    out={"ids":{k:p[0] for k,p in panels.items()},"geometry":geom,"splits":{}}
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,cal=groups[order[:80]].flatten(),groups[order[80:]].flatten()
        batches=torch.stack([torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+i))[:32] for i in range(64)])
        row={"train":ids[order[:80]].tolist(),"cal":ids[order[80:]].tolist(),"arms":{}}
        for mode in ("ordinary","pair","permutation","shuffled","increment"):
            delta=torch.zeros_like(old,requires_grad=True)
            opt=torch.optim.AdamW([delta],lr=1e-4,weight_decay=.001)
            for b in batches:
                ix=train[b]
                teacher=H[ix].float()@delta.T
                free=F[ix].float()@delta.T
                r=R[ix].float()
                loss=(teacher-E[ix].float()).square().mean()+(free-r).square().mean()
                p=forecast[ix].float()+free
                y=targets[ix].float()
                if mode=="shuffled":
                    # Same time indices, permute trajectories. Only the centered coordinates enter.
                    loss=loss+objective(p,y.roll(1,0),mode)
                elif mode=="increment":
                    err=free-r
                    loss=loss+(err-err.mean(1,keepdim=True)).square().mean()
                elif mode!="ordinary":
                    loss=loss+objective(p,y,mode)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                correction=F[cal]@delta.detach().double().T
                scale=((correction*R[cal]).sum()/correction.square().sum().clamp_min(1e-20)).clamp(0,1)
                w.copy_(old+scale.float()*delta)
                row["arms"][mode]={k:score(m,task,panel,k=="confirmation") for k,panel in panels.items()}
                row["arms"][mode]["scale"]=float(scale)
                w.copy_(old)
        out["splits"][str(seed)]=row
    (HERE/f"trajectory-assignment-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
