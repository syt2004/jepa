"""Exchange only a successor's response to a middle perturbation or only its endpoint residual."""
import itertools
import json
import sys

import numpy as np
import torch

from forecast_rotation import branch
from matched_repair_choice import repair_pair
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from trace_offset import test_sets


@torch.no_grad()
def measure(model, panel):
    ids, h, pre, actions, goals, _ = panel
    mid, _, sides = repair_pair(model,h,pre)
    p, lo, hi = [branch(model,h,pre,actions,x.float()).double() for x in (mid,*sides)]
    chord = hi-lo
    bias = (hi+lo)/2-p
    error = goals.double()-p
    gap = 2*((error-bias)*chord).mean(-1)
    torch.testing.assert_close(gap,(lo-goals).square().mean(-1)-(hi-goals).square().mean(-1))
    count = actions.shape[1]
    # Make a single action-blind reference from disjoint actions, for every balanced split.
    universe = set(range(count))
    costs = {}
    for refs in itertools.combinations(range(count),count//2):
        test = sorted(universe-set(refs))
        ref = list(refs)
        g = gap[:,test]
        d0 = chord[:,ref].mean(1,keepdim=True)
        b0 = bias[:,ref].mean(1,keepdim=True)
        e0 = error[:,ref].mean(1,keepdim=True)
        choices = {'fixed_oracle':g.mean(1,keepdim=True),
                   'shared_reader':((error[:,test]-b0)*d0).mean(-1),
                   'shared_error':((e0-bias[:,test])*chord[:,test]).mean(-1)}
        for k, v in choices.items():
            costs.setdefault(k,[]).append(((g.abs()-g*v.sign())/2).mean(1))
    regrets = {k:torch.stack(v).mean(0).numpy() for k,v in costs.items()}
    error0 = error.square().mean((1,2)).numpy()
    fixed = regrets['fixed_oracle']
    assert fixed.sum()>0
    return {'ids':ids,'actions':count,'split_count':len(costs['fixed_oracle']),
            'fixed_oracle_regret_pct':ratios(100*fixed,error0),
            'regret_pct':{k:ratios(100*v,error0) for k,v in regrets.items()},
            'oracle_gain_recovered_pct':{k:ratios(100*(fixed-v),fixed) for k,v in regrets.items()}}


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        panels = test_sets(task,set())
        m = model_for(task,panels['shared'][2].shape[-1]//5).eval().requires_grad_(False)
        result = {k:measure(m,panel) for k,panel in panels.items()}
        (HERE/f'repair-action-cross-{task}.json').write_text(json.dumps(result,allow_nan=False))
        print(task,result['shared']['oracle_gain_recovered_pct'],flush=True)
