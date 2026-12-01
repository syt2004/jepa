"""Does an exact comparison-preserving transformation extend beyond its three witnesses?"""
import json
import sys
from itertools import combinations

import numpy as np
import torch

from action_interaction import shared, grid
from method_pilot import HERE,model_for
from prefix_comparisons import equivalent


def tally(c, truth, d):
    k = d.shape[1]
    a,b,g = np.array([(a,b,g) for a,b in combinations(range(k),2)
                      for g in range(k) if g not in (a,b)]).T
    margin = c[:,a,g]-c[:,b,g]
    target = truth[:,a,g]-truth[:,b,g]
    dp = d[:,a,g]-d[:,b,g]
    valid = abs(dp)>.01*np.ptp(d,axis=(1,2))[:,None]
    return {name:(score*valid).sum(1) for name,score in (
        ("count",np.ones_like(dp)),("change",np.sign(target)!=np.sign(margin)),
        ("correct",(1+np.sign(margin)*np.sign(dp))*.5),
        ("truth_correct",(1+np.sign(target)*np.sign(dp))*.5))}


@torch.no_grad()
def run(task):
    ids,h,pre,actions,y,d = shared(task)
    model = model_for(task,actions.shape[-1]//5).eval()
    p = grid(model,h,pre,actions,False)
    mid = model.predict(h[:,:2],model.action_encoder(pre))[:,-1].double()
    records = {}
    residuals = []
    errors = []
    for a,b in combinations(range(y.shape[1]),2):
        pred = torch.stack((mid,p[:,a],p[:,b]),1)
        observed = torch.stack((h[:,2].double(),y[:,a],y[:,b]),1)
        q,scale = equivalent(pred,observed)
        residuals.append(((q-pred).square().sum((1,2)) / (pred-observed).square().sum((1,2)).clamp_min(1e-20)).numpy())
        k = [i for i in range(y.shape[1]) if i not in (a,b)]
        held = y[:,k]
        truth = (held[:,:,None]-held[:,None]).square().mean(-1)
        # T(v) = scale*v + offset, determined by the three revealed sites.
        intercept = (q-scale[:,None,None]*observed).mean(1,keepdim=True)
        new = scale[:,None,None]*held + intercept
        costs = (new[:,:,None]-held[:,None]).square().mean(-1)
        defect = ((scale-1)[:,None]*held.square().mean(-1)+2*(intercept*held).mean(-1))*scale[:,None]
        actual = (costs-costs[:,:1])-scale[:,None,None]*(truth-truth[:,:1])
        err = (actual-(defect-defect[:,:1])[:,:,None]).abs().max().item()
        errors.append(err)
        for mode, sites in (("transferred",new),("native",p[:,k])):
            c = (sites[:,:,None]-held[:,None]).square().mean(-1)
            scores = tally(c.numpy(),truth.numpy(),d[:,k][:,:,k])
            if mode=="transferred":
                positive = (scale>1e-12).numpy()
                scores["positive_count"] = scores["count"]*positive
                scores["positive_change"] = scores["change"]*positive
            for key,score in scores.items():
                records.setdefault(mode,{}).setdefault(key,[]).append(score)
    out={name:{key:np.sum(vals,axis=0).tolist() for key,vals in data.items()} for name,data in records.items()}
    out.update(ids=ids, fitted_error_fraction=np.mean(residuals,axis=0).tolist(),formula_max_error=max(errors))
    assert max(errors)<1e-7
    (HERE/f"prefix-geometry-extension-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
