"""Which physical preferences change when a factual target is fitted to its own prediction?"""
from itertools import combinations
import json
import sys

import numpy as np
import torch

from goal_log_odds import rollout
from method_pilot import HERE,model_for
from trace_offset import test_sets


def cost(p,g):
    return ((p[:,:,None]-g[:,None])**2).mean(-1)


def tally(left,right,phys,valid):
    before=left*phys
    after=right*phys
    lost=((before>0)&(after<0)&valid).sum(1)
    gained=((before<0)&(after>0)&valid).sum(1)
    tie=(((before==0)|(after==0))&valid).sum()
    counts=valid.sum(1)
    w=np.random.default_rng(5091).multinomial(len(left),np.full(len(left),1/len(left)),5000)
    ratio=100*(w@(gained-lost))/(w@counts).clip(min=1)
    return {"eligible":int(counts.sum()),"lost":int(lost.sum()),"gained":int(gained.sum()),"ties":int(tie),
            "net_pp":float(100*(gained-lost).sum()/max(1,counts.sum())),
            "ci":np.quantile(ratio,[.025,.975]).tolist()}


@torch.no_grad()
def run(task):
    panels=test_sets(task,set())
    data={}
    for tag,(ids,h,prev,actions,targets,phys) in panels.items():
        m=model_for(task,actions.shape[-1]//5).eval().requires_grad_(False)
        p=rollout(m,h,prev,actions).double().numpy()
        y=targets.double().numpy()
        C=cost(p,y)
        final=cost(p,p)
        n,k=p.shape[:2]
        i,j,g=np.array([(i,j,g) for i,j in combinations(range(k),2) for g in range(k)]).T
        diff=lambda d:d[:,j,g]-d[:,i,g]
        first,last,answer=diff(C),diff(final),diff(phys)
        own=(i==g)|(j==g)
        # At any point on the segment a previously positive own-action margin stays positive,
        # except when the predictions themselves coincide (zero margin at both ends).
        correct=(first*answer>0)&(np.abs(answer)>.01)&own
        assert not ((last*answer<=0)&correct).any()
        info={"ids":ids,"steps":{}}
        for alpha in (.1,.5,1.):
            truth=cost(p,(1-alpha)*y+alpha*p)
            new=diff(truth)
            np.testing.assert_allclose(new,(1-alpha)*first+alpha*last,atol=1e-12,rtol=1e-7)
            info["steps"][str(alpha)]={role:{str(margin):tally(first,new,answer,(np.abs(answer)>margin)&mask)
                                        for margin in (.01,.25)} for role,mask in (("own",own),("other",~own))}
        data[tag]=info
    (HERE/f"target-bisector-{task}.json").write_text(json.dumps(data,allow_nan=False))
    print(task,data["natural"]["steps"]["1.0"]["other"]["0.01"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        run(name)
