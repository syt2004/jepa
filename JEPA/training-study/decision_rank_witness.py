"""Use ordinal positions among reference outcomes to compare a real and a predicted cost."""
import json
import sys
from itertools import permutations

import numpy as np
import torch

from action_interaction import shared
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank


def witness(actual,rival,actual_refs,predicted_refs):
    # Require disjoint rank intervals, including ties with reference values.
    low=(actual_refs<actual[...,None]).sum(-1)
    high=(actual_refs<=actual[...,None]).sum(-1)
    other_low=(predicted_refs<rival[...,None]).sum(-1)
    other_high=(predicted_refs<=rival[...,None]).sum(-1)
    return (low>other_high).to(torch.int8)-(high<other_low).to(torch.int8)


def reference_choice(p,y,rival,goals,refs,goal_ids):
    # Shapes: one row per factual transition, all other batch endpoints provide goals.
    cp=torch.cdist(p.double(),goals.double()).square()
    cr=torch.cdist(rival.double(),goals.double()).square()
    cy=torch.cdist(y.double(),goals.double()).square()
    # Same finite reference set on the observed and predicted sides. Exclude the goal itself.
    rows=torch.arange(len(p))[:,None]
    actual=cy[rows,goal_ids]
    competitor=cr[rows,goal_ids]
    indices=refs[:,None,:].expand(-1,goal_ids.shape[1],-1)
    indices=indices[indices!=goal_ids[:,:,None]].reshape(len(p),goal_ids.shape[1],-1)
    gg=goal_ids[:,:,None]
    vote=witness(actual,competitor,cy[indices,gg],cp[indices,gg])
    initial=(cp[rows,goal_ids]-competitor).sign()
    return (vote*initial<0).float().mean(1),vote.ne(0).float().mean(1)


@torch.no_grad()
def run(t):
    panels={'eight':shared(t),'twelve':native_bank(t)}
    excluded=set().union(*(set(b[0]) for b in panels.values()))
    ids,z,u=training_data(t,excluded)
    m=model_for(t,u.shape[-1]//5).eval()
    saved={}
    ref_p=rollout(m,z[:,:3],u[:,:2],u[:,2:3])[:,0].double()
    ref_y=z[:,3].double()
    for name,(start,h,pre,act,y,d) in panels.items():
        p=rollout(m,h,pre,act).double()
        y=y.double()
        n,k=y.shape[:2]
        src=torch.arange(n)[:,None,None]
        i,j,g=torch.tensor(list(permutations(range(k),3))).T
        g3=g[None,:,None]
        keep=torch.tensor(np.ptp(d,axis=(1,2))>1e-10)[:,None]
        phys=torch.as_tensor(d[:,i,g]-d[:,j,g])
        keep=keep&(phys.abs()>.01*torch.tensor(np.ptp(d,axis=(1,2)))[:,None])
        truth=phys.sign()
        cp=torch.cdist(p,y).square()
        cy=torch.cdist(y,y).square()
        donor=torch.arange(n).roll(1)
        cp_foreign=torch.cdist(p[donor],y).square()
        cy_foreign=torch.cdist(y[donor],y).square()
        ix=torch.arange(k).expand(len(i),k)
        ix=ix[(ix!=i[:,None])&(ix!=j[:,None])&(ix!=g[:,None])].reshape(len(i),k-3)
        cp_log=torch.cdist(y,ref_p)
        cy_log=torch.cdist(y,ref_y)
        ca,cb,ya=cp[:,i,g],cp[:,j,g],cy[:,i,g]
        initial=(ca-cb).sign()
        full=(ya-cy[:,j,g]).sign()
        arms={'raw':(ya-cb).sign()}
        for label,yr,pr in [('local',cy[src,ix[None],g3],cp[src,ix[None],g3]),
                            ('foreign',cy_foreign[src,ix[None],g3],cp_foreign[src,ix[None],g3]),
                            ('log',cy_log[:,g].square(),cp_log[:,g].square())]:
            arms[label]=witness(ya,cb,yr,pr)
            arms[label+'_shift']=(ya-cb-(yr-pr).mean(-1)).sign()
        result={}
        for label,vote in arms.items():
            moved=(vote*initial<0)&keep
            final=torch.where(vote==0,initial,vote)
            vals=dict(decided=(vote!=0)&keep,flips=moved,good=moved&(final*truth>0),
                      latent_good=moved&(final*full>0),hits=(1+final*truth)/2*keep)
            result[label]={k:v.sum(1).tolist() for k,v in vals.items()}
        saved[name]=dict(ids=start,count=keep.sum(1).tolist(),base=((1+initial*truth)/2*keep).sum(1).tolist(),
                         full=((1+full*truth)/2*keep).sum(1).tolist(),arms=result)
    (HERE/f'rank-witness-{t}.json').write_text(json.dumps(dict(train=ids.tolist(),panels=saved),allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
