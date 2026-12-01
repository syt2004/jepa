"""Distinguish knowing the shape of an action menu from placing it in the right latent frame."""
import json
from itertools import combinations

import numpy as np
import torch

from action_interaction import shared,grid
from method_pilot import HERE,model_for
from spatial_current import scoring


def centred(v):
    return v-v.mean(1,keepdim=True)


def distances(x):
    return torch.cdist(x,x).square()


def relation(v):
    x=centred(v)
    g=x@x.mT
    return g/g.flatten(1).norm(dim=1).clamp_min(1e-15)[:,None,None]


def reconstruct(x,y,w,h):
    # Coordinates of an unobserved action are fitted only against its predicted
    # distances to witnessed actions. Real outcomes are exposed for the witnesses.
    xa=x[:,w]
    ya=y[:,w]
    base=centred(xa)
    ref=x[:,h]-xa.mean(1,keepdim=True)
    gram=base@base.mT
    threshold=1e-6*gram.diagonal(dim1=-2,dim2=-1).sum(1)
    ridge=threshold.clamp_min(1e-15)[:,None,None]*torch.eye(len(w),dtype=x.dtype)
    alpha=torch.linalg.solve(gram+ridge,base@ref.mT).mT
    return ya.mean(1,keepdim=True)+alpha@centred(ya)


def run(task):
    ids,h,pre,a,y,dist=shared(task)
    m=model_for(task,a.shape[-1]//5).eval()
    q=grid(m,h,pre,a,False)
    r=grid(m,h,pre,a,True)
    y=y.double()
    cq=centred(q)
    common=(cq.sum(0,keepdim=True)-cq)/(len(cq)-1)
    geom=lambda x,y:(relation(x)-relation(y)).square().sum((1,2))
    menus={"own":q,"true_middle":r,"wrong_state":q.roll(1,0),"action_mean":common,
           "commands":a.double(),"wrong_action":q.roll(1,1),"true":y}
    menus.update(direct=q,translation=q)
    scores={}
    for tag,x in menus.items():
        rows=[]
        for w in combinations(range(a.shape[1]),4):
            rest=[i for i in range(a.shape[1]) if i not in w]
            if tag=="direct":
                pred=x[:,rest]
            elif tag=="translation":
                pred=x[:,rest]-x[:,w].mean(1,keepdim=True)+y[:,w].mean(1,keepdim=True)
            else:
                pred=reconstruct(x,y,list(w),rest)
            actual=y[:,rest]
            cost=(pred[:,:,None]-actual[:,None]).square().mean(-1).numpy()
            rows.append(scoring(cost,dist[:,rest][:,:,rest]))
        scores[tag]=dict(shape_error=geom(x,y).tolist(),
                         correct=np.sum([s["correct"] for s in rows],axis=0).tolist(),
                         count=np.sum([s["count"] for s in rows],axis=0).tolist(),
                         regret=np.mean([s["regret"] for s in rows],axis=0).tolist())
    g,f=relation(q),relation(y)
    agreement=(f*g).sum((1,2))
    all_wrong=(f*(g.sum(0,keepdim=True)-g)).sum((1,2))/(len(g)-1)
    (HERE/f"action-landmarks-{task}.json").write_text(json.dumps(dict(ids=ids,arms=scores,
                    true_context_advantage=(agreement-all_wrong).tolist()),allow_nan=False))
    print(task,{k:round(sum(v["correct"])/sum(v["count"]),3) for k,v in scores.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in ("reacher","pusht","cube","tworooms"):
        run(task)
