"""Compare equal-length repairs based on partial-goal rankings or ordinary directional error."""
import json
import sys
import torch
import torch.nn.functional as F
from anchored_radius import branch
from method_pilot import HERE
from partial_goal import coordinates
from trace_offset import assemble,test_sets
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    model,x,_,ids,*_=assemble(task)
    source=x[:,3]-x[:,1]
    cases=test_sets(task,set(ids))
    result={"train":ids.tolist(),"ids":{k:v[0] for k,v in cases.items()},"seeds":{}}
    for seed in (117,941,2027):
        ix=torch.randperm(len(source),generator=torch.Generator().manual_seed(seed))[:64]
        unit=F.normalize(source[ix].double(),dim=1)
        entry={}
        for tag,case in cases.items():
            _,_,_,dist,_,pred,target,_=branch(model,task,case,immediate=True)
            q,y=pred.double(),target.double()
            n,k,d=q.shape
            dirs={name:[] for name in ("cell","raw","full","wrong")}
            shares=[]
            cosines=[]
            for j in range(k):
                ordered=q[:,[j,*[s for s in range(k) if s!=j]]]
                e,b=coordinates(ordered,y[:,j],unit)
                r=-e
                component=r.sign()*(r.abs()-b).clamp_min(0)
                wrong=r.sign()*(r.abs()-b.roll(1,1)).clamp_min(0)
                choices={"cell":component@unit,"wrong":wrong@unit,"raw":r@unit,"full":y[:,j]-q[:,j]}
                shares.append((component!=0).double().mean(1))
                cosines.append(F.cosine_similarity(choices["cell"],choices["raw"]))
                active=(choices["cell"].norm(dim=1)>1e-12)
                size=choices["full"].norm(dim=1)*active
                for name,v in choices.items():
                    dirs[name].append(size[:,None]*F.normalize(v,dim=1,eps=1e-15))
            record={"active_fraction":torch.stack(shares,1).mean(1).tolist(),
                    "gradient_cosine":torch.stack(cosines,1).mean(1).tolist(),"steps":{}}
            directions={name:torch.stack(v,1) for name,v in dirs.items()}
            for f in (.1,.3,1.):
                out={}
                for name,v in {"native":torch.zeros_like(q),**directions}.items():
                    c=(q[:,:,None]+f*v[:,:,None]-y[:,None]).square().mean(-1)
                    out[name]=pair_metrics(c.numpy(),dist)
                record["steps"][str(f)]=out
            entry[tag]=record
        result["seeds"][str(seed)]=entry
    (HERE/f"partial-goal-oracle-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
