"""How consequential are native mistakes that remain after replacing predictions with actual images?"""
import json
import sys
from itertools import combinations

import numpy as np
import torch
from goal_log_odds import cost,rollout
from method_pilot import HERE,model_for
from motion_train import choose
from trace_offset import test_sets


def tally(a,b,physical):
    k=a.shape[1]
    i,j,g,h=np.array([(i,j,g,h) for i,j in combinations(range(k),2)
                      for g,h in combinations([v for v in range(k) if v not in (i,j)],2)]).T
    def gap(m):
        return np.stack((m[:,j,g]-m[:,i,g],m[:,j,h]-m[:,i,h]),-1)
    truth=gap(physical)
    def hit(m):
        return (1+np.sign(gap(m))*np.sign(truth))/2
    pre,real=hit(a),hit(b)
    rows={}
    for threshold in (.01,.1,.25,.5,1.):
        keep=(truth.prod(-1)<0)&(np.abs(truth).min(-1)>threshold)
        origin,after=pre.prod(-1),real.prod(-1)
        total=int(keep.sum())
        rows[str(threshold)]={"trials":total,"starts":int(keep.any(1).sum()),
            "native_correct":float((keep*origin).sum()),"real_correct":float((keep*after).sum()),
            "wrong_remains":float((keep*(1-origin)*(1-after)).sum()),
            "wrong_initially":float((keep*(1-origin)).sum())}
    for m,name in ((a,"native"),(b,"real")):
        selected,best=choose(m,physical,True)
        err=selected-best
        rows[name+"_regret"]={"mean":float(err.mean()),"p90":float(np.quantile(err,.9)),
                              "over_quarter":int((err>.25).sum()),"total":err.size}
    return rows


@torch.no_grad()
def run(t):
    panels=test_sets(t,set())
    m=model_for(t,panels["natural"][3].shape[-1]//5).eval().requires_grad_(False)
    out={}
    for tag,(_,h,prev,act,y,physical) in panels.items():
        eye=torch.eye(y.shape[-1],dtype=torch.double)
        out[tag]=tally(cost(rollout(m,h,prev,act),y,eye),cost(y,y,eye),physical)
    (HERE/f"goal-distance-severity-{t}.json").write_text(json.dumps(out,allow_nan=False))
    print(t,out["natural"]["0.25"],out["natural"]["real_regret"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
