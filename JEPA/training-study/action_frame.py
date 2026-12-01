"""Can a rotation learned from four executed actions transfer to four different actions?"""
import itertools
import json
import sys

import numpy as np
import torch

from action_interaction import grid,shared
from method_pilot import HERE,model_for
from witness_switch import pair_metrics


def rotate(x,p,y):
    """Least-squares orthogonal map on the paired span, identity on its complement."""
    # Resolve the underdetermined rotation by its closest-to-identity extension.
    n,k,d=p.shape
    joint=torch.cat([p,y],1).transpose(1,2)
    basis,_,_=torch.linalg.svd(joint,full_matrices=False)
    pp,yy=p@basis,y@basis
    gram=pp.transpose(1,2)@yy
    strength=gram.norm(dim=(1,2),keepdim=True).clamp_min(1e-15)
    eye=torch.eye(gram.shape[-1],dtype=gram.dtype)
    u,_,vh=torch.linalg.svd(gram+1e-6*strength*eye)
    rot=u@vh
    return x+(x@basis)@(rot-eye)@basis.transpose(1,2)


def distance_gram(y):
    x=y-y.mean(1,keepdim=True)
    g=x@x.transpose(1,2)
    return g/g.norm(dim=(1,2),keepdim=True).clamp_min(1e-15)


def run(task):
    ids,pre,prev,a,y,physical=shared(task)
    m=model_for(task,a.shape[-1]//5)
    q=grid(m,pre,prev,a,False)
    true_mid=grid(m,pre,prev,a,True)
    results={}
    for tag,p in (("forecast",q),("observed",true_mid)):
        accum={}
        for support in itertools.combinations(range(8),4):
            s=list(support)
            t=[i for i in range(8) if i not in s]
            op=p[:,s].mean(1,keepdim=True)
            oy=y[:,s].mean(1,keepdim=True)
            src=p[:,s]-op
            dest=y[:,s]-oy
            centered=p[:,t]-op
            rot=rotate(centered,src,dest)
            torch.testing.assert_close(torch.cdist(rot,rot),torch.cdist(centered,centered),atol=1e-6,rtol=1e-6)
            # Scale is estimated on the centered support and is shared by its four query points.
            alpha=(src*dest).sum((1,2))/src.square().sum((1,2)).clamp_min(1e-10)
            shifted=centered+oy
            for name,est in (("native",p[:,t]),("shift",shifted),("rotation",rot+oy),
                             ("wrong",rotate(centered,src,dest.roll(1,1))+oy),
                             ("scale",centered*alpha[:,None,None]+oy),
                             ("orientation_only",rot+op),("oracle",y[:,t])):
                cost=(est[:,:,None]-y[:,None,t]).square().mean(-1)
                stats=pair_metrics(cost.numpy(),physical[:,t][:,:,t])
                row=accum.setdefault(name,{"trials":np.zeros(len(ids)),"correct":np.zeros(len(ids)),"mse":np.zeros(len(ids))})
                for key in ("trials","correct"):
                    row[key]+=stats[key]
                row["mse"]+=(est-y[:,t]).square().mean((1,2)).numpy()/70
        results[tag]={k:{n:v.tolist() for n,v in row.items()} for k,row in accum.items()}
    out={"ids":ids,"arms":results}
    grams={"observations":distance_gram(y),"forecast":distance_gram(q),"observed_middle":distance_gram(true_mid)}
    # Centered squared Euclidean Gram shape varies with pose, even after orientation and scale are removed.
    out["shape"]={k:{"across":(v-v.roll(1,0)).square().sum((1,2)).tolist(),
                      "vs_actual":(v-grams["observations"]).square().sum((1,2)).tolist()} for k,v in grams.items()}
    (HERE/f"action-frame-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        for task in sys.argv[1:]:
            run(task)
