"""Equal-distance endpoint repairs on real six-way physical branches; simulator labels only for scoring."""
import json
import sys
from itertools import combinations

import numpy as np
import torch
from torch.nn.functional import normalize

from method_pilot import HERE, model_for


@torch.no_grad()
def run(task):
    with np.load(HERE/f"choice-branches-{task}.npz") as data:
        history, raw_prefix, actions, goals = [torch.from_numpy(data[k]) for k in ("pre","prefix","branches","end")]
        truth, ids = data["dist"], data["ids"]
    model = model_for(task,actions.shape[-1]//5).eval().requires_grad_(False)
    a = model.action_encoder(raw_prefix)
    mid = model.predict(history[:,:2],a)[:,-1]
    ctx = torch.cat([history[:,:2],mid[:,None]],1)
    n,k = goals.shape[:2]
    ctx = ctx[:,None].expand(n,k,3,-1).flatten(0,1)
    controls = torch.cat([a[:,None].expand(n,k,2,-1),model.action_encoder(actions)[:,:,None]],2).flatten(0,1)
    predicted = torch.cat([model.predict(x,b)[:,-1] for x,b in zip(ctx.split(64),controls.split(64))]).reshape_as(goals).double()
    goals = goals.double()
    last = history[:,2:3].double()
    error = predicted-goals
    unit_error = normalize(error,dim=-1,eps=1e-12)
    mean=goals.mean(1,keepdim=True)
    corrections={}
    for label,vec in (("segment",goals-last),("action",goals-mean),("common",mean-last)):
        delta = normalize(vec,dim=-1,eps=1e-12)
        correction = delta*(error*delta).sum(-1,keepdim=True)
        mirror = 2*unit_error*(correction*unit_error).sum(-1,keepdim=True)-correction
        torch.testing.assert_close(correction.norm(dim=-1),mirror.norm(dim=-1),atol=1e-9,rtol=1e-9)
        torch.testing.assert_close((error-correction).norm(dim=-1),(error-mirror).norm(dim=-1),atol=1e-9,rtol=1e-9)
        corrections[label]=correction
        corrections["mirror" if label=="segment" else label+"_mirror"]=mirror
    i,j,g = np.asarray([(i,j,g) for i,j in combinations(range(k),2) for g in range(k) if g not in (i,j)]).T
    gap = truth[:,i,g]-truth[:,j,g]
    valid = np.abs(gap)>.01
    diag = np.eye(k,dtype=bool)[None]
    best = np.where(diag,np.inf,truth).min(1)
    rows = {}
    endpoints={label:predicted-c for label,c in corrections.items()}
    endpoints.update(native=predicted,real=goals)
    for key,ends in endpoints.items():
        costs = (ends[:,:,None]-goals[:,None]).square().mean(-1).numpy()
        diff = costs[:,i,g]-costs[:,j,g]
        hit = (1+np.sign(gap)*np.sign(diff))*.5
        chosen = np.where(diag,np.inf,costs).argmin(1)
        actual = np.take_along_axis(truth,chosen[:,None],axis=1)[:,0]
        rows[key] = {"hit":(hit*valid).sum(1).tolist(),
                     "lost":((1-hit)*valid*np.abs(gap)).sum(1).tolist(),
                     "top_regret":(actual-best).mean(1).tolist()}
    summary = {"ids":ids.tolist(),"valid":valid.sum(1).tolist(),"arms":rows,
               "captured":corrections["segment"].square().sum((1,2)).tolist(),"total":error.square().sum((1,2)).tolist(),
               "variation":(goals-mean).square().sum((1,2)).tolist(),"movement":(goals-last).square().sum((1,2)).tolist()}
    (HERE/f"segment-oracle-{task}.json").write_text(json.dumps(summary,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
