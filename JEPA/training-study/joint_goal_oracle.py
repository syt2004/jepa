"""Use candidate outcomes for supervision, reserve two distinct outcomes for scoring."""
from itertools import combinations
import json
import numpy as np
import torch
from action_plane_summary import summarize
from anchored_radius import branch
from fork_switch_fit import rollout
from goal_line_quotient import nearest_equivalent
from joint_goal_cost import shared_projection
from method_pilot import HERE,model_for
from trace_offset import test_sets


def measure(p,y,dist):
    n,k,d=p.shape
    out={m:np.zeros((2,n)) for m in ('joint','matched','pair_mean','pair_matched','original','actual')}
    for goals in combinations(range(k),2):
        gi=list(goals)
        support=[a for a in range(k) if a not in gi]
        a,b=p[:,support],y[:,support]
        residual=b-a
        joint=shared_projection(a,b)
        i,j=torch.triu_indices(len(support),len(support),1)
        v=torch.stack((a[:,i],a[:,j]),2)
        target=torch.stack((b[:,i],b[:,j]),2)
        edits=nearest_equivalent(v.flatten(0,1),target.flatten(0,1)).reshape_as(v)-v
        pooled=torch.zeros_like(a)
        pooled.index_add_(1,i,edits[:,:,0])
        pooled.index_add_(1,j,edits[:,:,1])
        pooled=a+pooled/(len(support)-1)
        def matched(u):
            return a+residual*((u-a).norm(dim=-1,keepdim=True)/residual.norm(dim=-1,keepdim=True).clamp_min(1e-12))
        physical=dist[:,support][:,:,gi]
        diff=physical[:,j]-physical[:,i]
        keep=(diff.prod(-1)<0)&(abs(diff).min(-1)>.01)
        for name,pts in [('joint',joint),('matched',matched(joint)),('pair_mean',pooled),('pair_matched',matched(pooled)),('original',a),('actual',b)]:
            cost=(pts[:,:,None]-y[:,None,gi]).square().sum(-1)
            hit=(1+np.sign(diff)*(cost[:,j]-cost[:,i]).sign().numpy())/2
            out[name]+=np.stack(((hit.prod(-1)*keep).sum(-1),keep.sum(-1)))
    arms={k:dict(correct=v[0].tolist(),trials=v[1].tolist()) for k,v in out.items()}
    return dict(arms=arms,vs_matched=summarize({k:[v] for k,v in arms.items()},'matched'),
                vs_pool=summarize({k:[v] for k,v in arms.items()},'pair_mean'))


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    out={}
    for task in ('reacher','pusht','cube','tworooms'):
        panels=test_sets(task,set())
        m=model_for(task,panels['natural'][3].shape[-1]//5).eval().requires_grad_(False)
        out[task]={}
        for name,panel in panels.items():
            _,_,_,dist,_,p,y,_=branch(m,task,panel,immediate=True)
            out[task][name]=measure(p,y,dist)
        if task=='pusht':
            with np.load(HERE/'logged-forks-pusht.npz') as f:
                z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
                dist=f['dist']
            p=torch.cat([rollout(m,s[:,:1].expand_as(s),a)[1] for s,a in zip(z.split(12),u.split(12))])
            out[task]['five']=measure(p.double(),y.double(),dist)
        print(task,flush=True)
    (HERE/'joint-goal-oracle.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
