"""Give two actions constrained linear readout updates; score two other actions toward a fifth."""
import json
import sys
from itertools import combinations, permutations

import numpy as np
import torch

from action_moment import collect
from history_response import coefficients,endpoints,prior,shared,native_bank,HERE,model_for,training_data


@torch.no_grad()
def audit(m,bank,axes,noise):
    ids,h,pre,actions,y,physical=bank
    n,k=actions.shape[:2]
    mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
    ctx=torch.cat((h[:,:2],mid[:,None]),1).repeat_interleave(k,0)
    raw=torch.cat((pre[:,None].expand(-1,k,-1,-1),actions[:,:,None]),2).flatten(0,1)
    f=collect(m,ctx,m.action_encoder(raw)).reshape(n,k,-1)
    p=m.pred_proj.net[-1](f.float()).double()
    f=torch.cat((f,torch.ones_like(f[:,:,:1])),2)
    residual=y.double()-p
    basis=torch.stack([(endpoints(m,h,pre,actions,mid+x)-endpoints(m,h,pre,actions,mid-x))*.5 for x in axes],2)
    w=coefficients(basis,residual,noise)
    y=y.double()
    a,b=np.array(list(permutations(range(k),2))).T
    pairs=np.array([[(c,d,g) for c,d in combinations([v for v in range(k) if v not in (ai,bi)],2)
                     for g in range(k) if g not in (ai,bi,c,d)] for ai,bi in zip(a,b)])
    c,d,g=pairs.transpose(2,0,1)
    true=physical[:,c,g]-physical[:,d,g]
    diameter=np.ptp(physical,axis=(1,2))[:,None,None]
    keep=(diameter>1e-10)&(np.abs(true)>.01*diameter)
    result={}
    for i in range(n):
        gram=f[i]@f[i].T
        influence=gram[a,:]/gram.diag()[a,None]
        base=residual[i,a]
        kba=influence[np.arange(len(a)),b]
        automatic=kba[:,None]*base
        other=f[i,b]-kba[:,None]*f[i,a]
        sq=other.square().sum(1)
        cross=other@f[i].T
        alpha=cross/sq[:,None].clamp_min(1e-15)
        # The extra update vanishes on a, by construction.
        assert alpha[np.arange(len(a)),a].abs().max()<1e-5
        shared=(w[i,a,:,None]*basis[i,b]).sum(1)
        scalar=shared.norm(dim=1,keepdim=True)/base.norm(dim=1,keepdim=True).clamp_min(1e-15)
        read=residual[i,b]
        moves=dict(ordinary=automatic,shared=shared,shrink=scalar*base,carry=base,
                   oracle=read,wrong=(w[i,a,:,None]*basis[i,b].roll(1,1)).sum(1))
        local=torch.arange(len(a))[:,None]
        foreign=(torch.arange(k)[None,:]!=torch.tensor(a)[:,None])&(torch.arange(k)[None,:]!=torch.tensor(b)[:,None])
        for name,v in moves.items():
            innovation=v-automatic
            # The unfitted nullspace component may spend at most the factual step's norm.
            cap=(base.norm(dim=1)*sq.sqrt()/(gram.diag()[a].sqrt()*innovation.norm(dim=1).clamp_min(1e-15))).clamp(max=1)
            forecast=p[i,None]+.5*(influence[:,:,None]*base[:,None]+
                                     (cap[:,None]*alpha)[:,:,None]*innovation[:,None])
            torch.testing.assert_close(forecast[local[:,0],a],p[i,a]+.5*base,atol=1e-7,rtol=1e-7)
            cost=(forecast.square().mean(2)[:,:,None]-2*forecast@y[i].T/p.shape[-1])
            gap=(cost[local,c,g]-cost[local,d,g]).numpy()
            correct=float((((1+np.sign(gap)*np.sign(true[i]))/2)*keep[i]).sum())
            err=float((forecast-y[i]).square().mean(2)[foreign].mean())
            row=result.setdefault(name,dict(hits=[],error=[],cap=[]))
            row['hits'].append(correct)
            row['error'].append(err)
            row['cap'].append(float(cap.mean()))
    return dict(ids=ids,count=keep.sum((1,2)).tolist(),arms=result)


if __name__=='__main__':
    task=sys.argv[1]
    torch.set_num_threads(1)
    banks={'eight':shared(task),'twelve':native_bank(task)}
    ids,z,u=training_data(task,set().union(*(set(b[0]) for b in banks.values())))
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    axes,noise=prior(m,z,u)
    result={k:audit(m,b,axes,noise) for k,b in banks.items()}
    (HERE/f'unseen-head-{task}.json').write_text(json.dumps(dict(fit=ids.tolist(),panels=result),allow_nan=False))
