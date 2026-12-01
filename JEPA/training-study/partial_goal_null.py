"""Separate rank reversals expected under random projections from real-motion directions."""
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from anchored_radius import branch
from method_pilot import HERE
from trace_offset import assemble,test_sets


def run(task):
    m,x,_,ids,*_=assemble(task)
    case=test_sets(task,set(ids))["natural"]
    _,_,_,dist,_,q,y,_=branch(m,task,case,immediate=True)
    q,y=q.double(),y.double()
    motion=F.normalize((x[:,3]-x[:,1]).double(),dim=1)
    motion=motion[motion.norm(dim=1)>.5]
    gen=torch.Generator().manual_seed(82311)
    normal=F.normalize(torch.randn(8192,q.shape[-1],generator=gen,dtype=q.dtype),dim=1)
    out={}
    for i in range(q.shape[1]):
        other=[j for j in range(q.shape[1]) if j!=i]
        a=(q[:,i]-y[:,i])[:,None]
        b=q[:,other]-y[:,i,None]
        minus=a-b
        plus=a+b
        # Projecting onto the predicted action-pair difference preserves its full squared-distance gap.
        # This holds for every goal. It also covers identical candidate endpoints (a tie).
        line=F.normalize(minus,dim=-1,eps=1e-15)
        gap=a.square().sum(-1)-b.square().sum(-1)
        shadow=(a*line).sum(-1).square()-(b*line).sum(-1).square()
        torch.testing.assert_close(gap,shadow,atol=1e-8,rtol=1e-8)
        norm=minus.norm(dim=-1)*plus.norm(dim=-1)
        rho=((minus*plus).sum(-1)/norm.clamp_min(1e-30)).clamp(-1,1)
        expected=torch.where(norm>1e-25,1-rho.acos()/torch.pi,0.)
        def validate(v):
            compare=(a@v.T).abs()>(b@v.T).abs()
            return compare.double().mean(2),compare.any(1).double().mean(1)
        rnd,any_random=validate(normal)
        actual,any_motion=validate(motion)
        whole=(a.square().sum(2)<=b.square().sum(2)).all(1)
        different=(dist[:,i,i,None]+.01<dist[:,other,i])
        for key,value in {"whole":whole,"pair_expected":expected.mean(1),"pair_random":rnd.mean(1),
                          "pair_motion":actual.mean(1),"any_random":any_random,"any_motion":any_motion,
                          "mean_abs_formula_error":(expected-rnd).abs().mean(1),
                          "max_gap_identity_error":(gap-shadow).abs().amax(1),
                          "physical_alternatives_differ":torch.from_numpy(different).double().mean(1)}.items():
            out.setdefault(key,[]).append(value.tolist())
    (HERE/f"partial-null-{task}.json").write_text(json.dumps({"ids":case[0],"directions":len(motion),"rows":out},allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        for t in sys.argv[1:]:
            run(t)
