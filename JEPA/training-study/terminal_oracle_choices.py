"""Directly count choices changed by giving a deployed model the true intermediate state."""
import json
import sys
from itertools import combinations

import numpy as np
import torch

from method_pilot import HERE,model_for
from motion_train import choose
from terminal_action_rescue import costs
from trace_offset import test_sets


def run(task):
    panels = test_sets(task,set())
    m = model_for(task,panels["shared"][2].shape[-1]//5).eval().requires_grad_(False)
    result = {}
    for name in ("shared","natural"):
        p = panels[name]
        d = p[-1]
        rolled,teacher = costs(m,p),costs(m,p,True)
        k = d.shape[1]
        a,b,g = np.array([(i,j,g) for i,j in combinations(range(k),2)
                          for g in range(k) if g not in (i,j)]).T
        phys = d[:,a,g]-d[:,b,g]
        valid = abs(phys)>.01*np.ptp(d,axis=(1,2))[:,None]
        old = np.sign(phys)*np.sign(rolled[:,a,g]-rolled[:,b,g])
        new = np.sign(phys)*np.sign(teacher[:,a,g]-teacher[:,b,g])
        margin = rolled[:,a,g]-rolled[:,b,g]
        correction = (teacher[:,a,g]-teacher[:,b,g])-margin
        fixed,broken = (old<0)&(new>0), (old>0)&(new<0)
        got,best = choose(rolled,d,True)
        oracle,_ = choose(teacher,d,True)
        record = {k:(v&valid).sum(1).tolist() for k,v in
                  (("fixed",fixed),("broken",broken),("initial_wrong",old<0),
                   ("large_enough",abs(correction)>=abs(margin)),
                   ("ties",(old==0)|(new==0)),("eligible",valid))}
        ratio = np.abs(correction[valid])/np.maximum(np.abs(margin[valid]),1e-20)
        record["ratio_quantiles_50_90_99"] = np.quantile(ratio,[.50,.90,.99]).tolist()
        # Within each fixed start and goal, subtract the common shift across legal actions.
        # A shared offset changes forecast costs but leaves every available ranking intact.
        legal = ~np.eye(k,dtype=bool)[None]
        shift = teacher-rolled
        common = (shift*legal).sum(1,keepdims=True)/(k-1)
        total = (shift**2*legal).sum((1,2))
        shared = ((common**2)*legal).sum((1,2))
        contrast = (((shift-common)**2)*legal).sum((1,2))
        np.testing.assert_allclose(total,shared+contrast,rtol=1e-9,atol=1e-20)
        record["shift_energy"] = {"all":total.tolist(),"common":shared.tolist(),"contrast":contrast.tolist()}
        # Independent sign flips per candidate preserve all absolute intervention sizes.
        # For each pair enumerate its four equally probable signs exactly.
        flips = np.zeros_like(margin)
        for sa,sb in ((1,1),(1,-1),(-1,1),(-1,-1)):
            flips += .25*(np.sign(margin+sa*shift[:,a,g]-sb*shift[:,b,g])!=np.sign(margin))
        record["random_sign_flips"] = (flips*valid).sum(1).tolist()
        record.update(ids=p[0],roll_regret=(got-best).mean(1).tolist(),
                      oracle_regret=(oracle-best).mean(1).tolist(),
                      best_action_improved=(oracle<got).sum(1).tolist(),
                      best_action_worsened=(oracle>got).sum(1).tolist(),
                      goals_per_start=k)
        result[name] = record
    (HERE/f"terminal-oracle-choices-{task}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
