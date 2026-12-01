"""Certify goal-dependent errors that no per-action score offsets can repair."""
import json
import sys
from itertools import combinations
import numpy as np
import torch
from anchored_radius import branch
from method_pilot import HERE
from trace_offset import assemble,test_sets


def deficits(cost,truth,candidates,queries,fraction,physical):
    # A row fixes three candidate actions and a SEPARATE pool of actual goal images.
    c=cost[:,candidates[:,:,None],queries[:,None,:]]
    d=truth[:,candidates[:,:,None],queries[:,None,:]]
    real=d[:,:,:,None]-d[:,:,None,:]  # i minus j: positive means j should win
    gap=c[:,:,:,None]-c[:,:,None,:]
    valid=real>(.01 if physical else 1e-8)
    neg=-1e6
    edge=(fraction*real-gap).masked_fill(~valid,neg).max(-1).values
    # edge[i,j] lower-bounds b_i-b_j. Both directed cycles have zero potential sum.
    two=torch.stack([(edge[:,:,a,b]+edge[:,:,b,a])/2 for a,b in combinations(range(3),2)],-1).amax(-1)
    three=torch.maximum((edge[:,:,0,1]+edge[:,:,1,2]+edge[:,:,2,0])/3,
                        (edge[:,:,1,0]+edge[:,:,0,2]+edge[:,:,2,1])/3)
    return two.clamp_min(0),three.clamp_min(0),valid.any(-1)


def triples(k):
    rows=list(combinations(range(k),3))
    return torch.tensor(rows),torch.tensor([[i for i in range(k) if i not in r] for r in rows])


def measure(cost,phys):
    a,g=triples(cost.shape[1])
    two,three,available=deficits(cost,phys,a,g,0.,True)
    # Only count triples for which all three unordered candidate pairs have a strict physical label.
    connected=(available|available.transpose(2,3))
    valid=connected[:,:,0,1]&connected[:,:,1,2]&connected[:,:,0,2]
    pos2,pos3=two>1e-9,three>1e-9
    return {k:(v&valid).sum(1).tolist() for k,v in {"trials":valid,"pair_wrong":pos2,"any_wrong":pos2|pos3,
                   "only_three":~pos2&pos3,"three_larger":three>two+1e-9}.items()}


def counterexample(cost,physical,ids):
    k=cost.shape[1]
    a,g=triples(k)
    two,three,available=deficits(cost,physical,a,g,0.,True)
    for row,col in torch.nonzero((two<=1e-9)&(three>1e-9)).tolist():
        candidates=a[col].tolist()
        queries=g[col]
        for cycle in (candidates,[candidates[0],candidates[2],candidates[1]]):
            edges=[]
            for i,j in zip(cycle,cycle[1:]+cycle[:1]):
                ok=physical[row,i,queries]-physical[row,j,queries]>.01
                if not ok.any():
                    break
                chosen=queries[ok]
                need=cost[row,j,chosen]-cost[row,i,chosen]
                idx=int(need.argmax())
                goal=int(chosen[idx])
                edges.append(dict(i=i,j=j,goal=goal,physical_i=float(physical[row,i,goal]),
                                  physical_j=float(physical[row,j,goal]),offset_i_minus_j_at_least=float(need[idx])))
            if len(edges)==3 and sum(q["offset_i_minus_j_at_least"] for q in edges)>1e-8:
                return dict(episode=ids[row],edges=edges)
    return None


def geometry_loss(p,y,g,candidates,queries,mode):
    # y and g contain real observations. Prefix and equal-horizon menus share this function.
    z=g.detach()
    cost=(p[:,:,None]-z[:,None]).square().mean(-1)
    truth=(y.detach()[:,:,None]-z[:,None]).square().mean(-1)
    if mode=="wrong":
        truth=truth.roll(1,0)
    two,three,_=deficits(cost,truth,candidates,queries,.5,False)
    return (two if mode=="pair" else torch.maximum(two,three)).mean()


@torch.no_grad()
def run(t):
    m,_,_,ids,*_=assemble(t)
    sets=test_sets(t,set(ids))
    panels={"follow":sets["natural"],**{"fork_"+k:v for k,v in sets.items()}}
    if t=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as d:
            panels["confirmation"]=(d["ids"].tolist(),*(torch.from_numpy(d[k]) for k in ("pre","prefix","branches","end")),d["dist"])
    result={}
    for tag,panel in panels.items():
        _,_,cost,dist,_,p,y,_=branch(m,t,panel,tag=="confirmation",tag.startswith("fork_"))
        phys=torch.from_numpy(dist).double()
        observed=(y[:,:,None]-y[:,None]).square().mean(-1)
        # Any action-only and goal-only offsets must cancel around each complete cycle.
        nuisance=torch.arange(cost.shape[1],dtype=cost.dtype)
        a,g=triples(cost.shape[1])
        v=deficits(cost,phys,a,g,0.,True)
        w=deficits(cost+nuisance[None,:,None]/10+nuisance[None,None,:]/7,phys,a,g,0.,True)
        for x,ref in zip(v[:2],w[:2]):
            torch.testing.assert_close(x,ref,atol=1e-10,rtol=1e-8)
        zero=measure(phys,phys)
        assert sum(zero["any_wrong"])==0
        result[tag]={"ids":panel[0],"native":measure(cost,phys),"end":measure(observed,phys),
                     "example":counterexample(cost,phys,panel[0])}
    (HERE/f"choice-cycles-{t}.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for t in sys.argv[1:]:
        run(t)
