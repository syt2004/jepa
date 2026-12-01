"""Reliability of action-difference supervision across disjoint sets of other plans."""
from itertools import combinations
import json
import numpy as np
import torch
from fork_switch_fit import rollout
from joint_goal_cost import shared_projection
from method_pilot import HERE,model_for


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    with np.load(HERE/'logged-forks-pusht.npz') as f:
        z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
        ids=f['groups']
    m=model_for('pusht',2).eval().requires_grad_(False)
    p=torch.cat([rollout(m,s[:,:1].expand_as(s),a)[1] for s,a in zip(z.split(12),u.split(12))]).double()
    y=y.double()
    # Only 56 distinct five-action menus. Each pair of held actions is scored
    # against all ten disjoint partitions of the six remaining alternatives.
    menus={}
    for menu in combinations(range(8),5):
        idx=list(menu)
        shift=shared_projection(p[:,idx],y[:,idx])-p[:,idx]
        menus[menu]=dict(zip(menu,shift.unbind(1)))
    sums={k:torch.zeros(len(ids),2,dtype=torch.double) for k in ('difference','individual','common')}
    def accumulate(key,u,v):
        sums[key]+=torch.stack((2*(u*v).sum(-1),u.square().sum(-1)+v.square().sum(-1)),1)
    for a,b in combinations(range(8),2):
        rest=sorted(set(range(8))-{a,b})
        for other in combinations(rest[1:],2):
            left={rest[0],*other}
            right=set(rest)-left
            ua=menus[tuple(sorted({a,b}|left))]
            ub=menus[tuple(sorted({a,b}|right))]
            accumulate('difference',ua[a]-ua[b],ub[a]-ub[b])
            accumulate('individual',ua[a],ub[a])
            accumulate('individual',ua[b],ub[b])
            accumulate('common',(ua[a]+ua[b])/2,(ub[a]+ub[b])/2)
    w=np.random.default_rng(83870).multinomial(len(ids),np.ones(len(ids))/len(ids),6000)
    out={'groups':ids.tolist(),'agreement':{},'counts':{}}
    for key,val in sums.items():
        num,den=val.numpy().T
        out['counts'][key]=val.tolist()
        out['agreement'][key]=[float(num.sum()/den.sum()),*np.quantile((w@num)/(w@den),[.025,.975]).tolist()]
    (HERE/'joint-goal-repeat.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
