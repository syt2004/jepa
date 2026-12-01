"""Exact minimum number of rank edits for comparability by a symmetric endpoint distance."""
from itertools import combinations
import json
import sys

import numpy as np
import torch

from goal_log_odds import rollout
from method_pilot import HERE,model_for
from target_bisector import cost
from trace_offset import test_sets


def orders(C,D):
    n=len(C)
    k=C.shape[1]
    pairs=list(combinations(range(k),2))
    lookup={pair:i for i,pair in enumerate(pairs)}
    V=len(pairs)
    pref=np.zeros((n,V,V),np.int16)
    gold=np.zeros_like(pref)
    for center in range(k):
        for i,j in combinations([v for v in range(k) if v!=center],2):
            a,b=[lookup[tuple(sorted((v,center)))] for v in (i,j)]
            diff=C[:,j,center]-C[:,i,center]
            real=D[:,j,center]-D[:,i,center]
            for v,w,s in ((a,b,1),(b,a,-1)):
                pref[:,v,w]=s*diff>1e-12
                gold[:,v,w]=s*real>.01
    return pref,gold


def optimal(pref,gold,maximum=False):
    # Adding v LAST reverses its outgoing comparisons into the preceding subset.
    # Integer place value gives exact lexicographic priority to minimum model edits.
    n,V,_=pref.shape
    factor=int(gold.sum((1,2)).max())+1
    weights=pref.astype(np.int32)*factor+(-gold if maximum else gold)
    bit=np.arange(1<<V)
    members=((bit[:,None]>>np.arange(V))&1).astype(np.int32)
    cardinality=members.sum(1)
    out=[]
    for start in range(n):
        before=members@weights[start].T
        dp=np.full(len(bit),10000000,dtype=np.int32)
        dp[0]=0
        for size in range(1,V+1):
            S=bit[cardinality==size]
            prev=S[:,None]^(1<<np.arange(V))
            scores=np.where(members[S]>0,dp[prev]+before[S],10000000)
            dp[S]=scores.min(1)
        out.append(dp[-1])
    out=np.array(out)
    primary=(out+factor-1)//factor if maximum else out//factor
    secondary=(out-primary*factor)*(-1 if maximum else 1)
    return primary,secondary


def cycle_edges(graph):
    reachable=graph.astype(bool).copy()
    for v in range(len(graph)):
        reachable|=reachable[:,v:v+1]&reachable[v:v+1,:]
    return reachable.T&graph.astype(bool)


def audit(ids,c,physical,real_images):
    pref,gold=orders(c,physical)
    image_pref,_=orders(cost(real_images,real_images),physical)
    ordinary=(pref*gold.transpose(0,2,1)).sum((1,2))
    low,best=optimal(pref,gold)
    high,worst=optimal(pref,gold,True)
    np.testing.assert_equal(low,high)
    assert (best<=worst).all()
    # Gold is physically ordered; on a fully observed physical comparison graph
    # the optimal symmetric representative can achieve zero physical reversals.
    assert not any(cycle_edges(g).any() for g in gold)
    cyclic_wrong=[]
    cyclic_comp=[]
    persistent=[]
    outside=[]
    for graph,target,image_order in zip(pref,gold,image_pref):
        cyclic=cycle_edges(graph)
        cyclic_wrong.append(int((cyclic*target.T).sum()))
        cyclic_comp.append(int(cyclic.sum()))
        wrong=graph.astype(bool)&target.T.astype(bool)
        outside.append(int((wrong&~cyclic).sum()))
        persistent.append(int((wrong&~cyclic&image_order.astype(bool)).sum()))
    out={"ids":ids,"trials":gold.sum((1,2)).tolist(),"original_errors":ordinary.tolist(),
         "ties_on_clear":(gold*(1-pref-pref.transpose(0,2,1))).sum((1,2)).tolist(),
         "minimum_edits":low.tolist(),"best_physical_errors_at_minimum":best.tolist(),
         "worst_physical_errors_at_minimum":worst.tolist(),"all_cycle_errors":cyclic_wrong,"cycle_edges":cyclic_comp,
         "errors_outside_cycles":outside,"outside_still_wrong_with_real_endpoints":persistent}
    return out


@torch.no_grad()
def run(task):
    ids,h,pre,actions,y,physical=test_sets(task,set())["natural"]
    m=model_for(task,actions.shape[-1]//5).eval().requires_grad_(False)
    p=rollout(m,h,pre,actions)
    true_y=y.double().numpy()
    out=audit(ids,cost(p.double().numpy(),true_y),physical,true_y)
    k=actions.shape[1]
    mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    h3=torch.cat((h[:,1:2],mid[:,None]),1).repeat_interleave(k,0)
    h3=torch.cat((h3,p.flatten(0,1)[:,None]),1)
    tag="aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{tag}-{task}.npz") as after:
        np.testing.assert_array_equal(ids,after["ids"])
        a3=torch.cat((pre[:,-1:].repeat_interleave(k,0),actions.flatten(0,1)[:,None],
                      torch.from_numpy(after["action"]).repeat_interleave(k,0)),1)
        q=m.predict(h3,m.action_encoder(a3))[:,-1].reshape_as(p).double().numpy()
        targets=after["end"].astype(float)
        out["third"]=audit(ids,cost(q,targets),after["dist"],targets)
    (HERE/f"symmetric-order-ceiling-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,{k:sum(v) for k,v in out["third"].items() if k!="ids"},flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task_name in sys.argv[1:]:
        run(task_name)
