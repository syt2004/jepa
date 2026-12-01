"""Test the gradient-conflict mechanism at up to 128 logged forecast constraints."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

from action_plane_summary import summarize
from equal_loss_geometry import logged_states,proposed_change
from forecast_rotation import training_data,score
from goal_log_odds import rollout
from method_pilot import HERE,SEEDS,model_for
from projector_credit import pairs,training_error
from trace_offset import test_sets


def gradients(m,z,u):
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    a=m.action_encoder(u.unfold(1,3,1).transpose(2,3).flatten(0,1))
    out=[]
    for x0,ac in zip(x.split(32),a.split(32)):
        h=x0.detach().requires_grad_()
        loss=training_error(m,h,ac)
        g,=torch.autograd.grad(loss.sum(),h)
        out.append((x0.transpose(1,2)@g).flatten(1))
    return torch.cat(out).reshape(len(z),3,-1)


def run(task):
    ids,z,u=training_data(task,set())
    s=logged_states(task)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    guards=gradients(m,z,u)
    ac=m.action_encoder(u)
    physical=test_sets(task,set(ids))['natural']
    _,h,pre,cmd,y,truth=physical
    out={'physical_ids':physical[0],'seed':{}}
    counts={}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(z),generator=gen)
        bank,cal,check=order[:40],order[40:88],order[88:]
        change=proposed_change(z[bank],s[bank],gen).flatten()
        change=F.normalize(change,dim=0)
        perm=torch.randperm(3*len(cal),generator=gen)
        v=F.normalize(guards[cal].flatten(0,1)[perm].double(),dim=-1)
        gram=v@v.T
        target=v@change
        i,k,j,l=pairs(s[check],gen)
        all_state=s[bank]
        scale=all_state[torch.isfinite(all_state).all(-1)].std(0).clamp_min(1e-5)
        label=((s[check][i,k]-s[check][j,l])/scale).square().sum(-1)
        delta=z[check][i,k]-z[check][j,l]
        row={'bank':ids[bank].tolist(),'guards':ids[cal].tolist(),'held':ids[check].tolist(),'sizes':{}}
        with torch.no_grad():
            for count in (-1,0,12,48,128):
                d=change
                if count>0:
                    mat=gram[:count,:count]
                    w=torch.linalg.pinv(mat,hermitian=True,rtol=1e-9)@target[:count]
                    d=d-v[:count].T@w
                    assert (v[:count]@d).abs().max()<1e-5
                size=float(d.norm())
                step=.5 if count>=0 else 0.
                T=torch.eye(z.shape[-1])+step*F.normalize(d,dim=0).reshape(z.shape[-1],-1).float()
                dt=(delta@T).square().sum(-1).double()
                corr=F.cosine_similarity(dt-dt.mean(),label-label.mean(),dim=0)
                held=training_error(m,z[check,:4]@T,ac[check,:3])
                p=rollout(m,h@T,pre,cmd)
                counts.setdefault(str(count),[]).append(score(p,y@T,truth))
                row['sizes'][str(count)]={'retained_norm':size,'held_mse':float(held.mean()),'held_corr':float(corr),
                    'norm_step':float((T-torch.eye(len(T))).norm())}
        out['seed'][str(seed)]=row
    out['vs_native']=summarize(counts,'-1')
    out['vs_direct']=summarize(counts,'0')
    (HERE/f'projector-guard-size-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['vs_direct']['128'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
