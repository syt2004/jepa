"""Test the missing-action correction directly. No target from b enters a proposed repair."""
import json
import sys
from itertools import permutations

import numpy as np
import torch

from decision_path import shared,native_bank,model_for,HERE
from goal_log_odds import rollout


@torch.no_grad()
def probe(task,bank):
    ids,h,pre,actions,y,phys=bank
    m=model_for(task,pre.shape[-1]//5).eval()
    p=rollout(m,h,pre,actions).double()
    y=y.double()
    k=y.shape[1]
    a,b=np.array(list(permutations(range(k),2))).T
    gs=np.array([[g for g in range(k) if g not in (i,j)] for i,j in zip(a,b)])
    n=torch.arange(len(ids))[:,None,None]
    true_gap=phys[:,a[:,None],gs]-phys[:,b[:,None],gs]
    diameter=np.ptp(phys,axis=(1,2))[:,None,None]
    mask=(np.abs(true_gap)>.01*diameter)&(diameter>1e-10)
    factual=y[:,a]-p[:,a]
    actual=y[:,b]-p[:,b]
    axis=p[:,a]-p[:,b]
    axis=axis/axis.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    def reflect(v):
        return factual-2*(factual*v).sum(-1,keepdim=True)*v
    wrong=axis.roll(1,0)
    variants=dict(carry=factual,reflect=reflect(axis),wrong_axis=reflect(wrong),
                  perpendicular=(factual+reflect(axis))/2,random_perpendicular=(factual+reflect(wrong))/2,
                  one=torch.zeros_like(factual),oracle=actual)
    scores={}
    for name,v in variants.items():
        item=dict(dot=(actual*v).mean((1,2)).tolist(),energy=v.square().mean((1,2)).tolist())
        for dose in (.25,.5,1.):
            pa=p[:,a]+dose*factual
            pb=p[:,b]+dose*v
            # Cancel goal-squared norms; limit memory to (#pairs x #goals) per start.
            all_gaps=(pa.square().mean(-1)-pb.square().mean(-1))[:,:,None]-2*((pa-pb)@y.transpose(1,2))/p.shape[-1]
            gaps=all_gaps[n,torch.arange(len(a))[None,:,None],gs].numpy()
            item[str(dose)]=(((1+np.sign(gaps)*np.sign(true_gap))/2*mask).sum((1,2))).tolist()
        scores[name]=item
    return dict(ids=ids,count=mask.sum((1,2)).tolist(),actual_energy=actual.square().mean((1,2)).tolist(),arms=scores)


if __name__=='__main__':
    task=sys.argv[1]
    torch.set_num_threads(1)
    result={name:probe(task,bank) for name,bank in [('eight',shared(task)),('twelve',native_bank(task))]}
    (HERE/f'paired-residual-{task}.json').write_text(json.dumps(result,allow_nan=False))
