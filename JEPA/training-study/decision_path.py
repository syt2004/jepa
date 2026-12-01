"""Follow both forecasts all the way to their measured endpoints; keep the third goal fixed."""
import json
import sys
from itertools import permutations

import numpy as np
import torch

from action_interaction import shared
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank


def intervals(d0,d1,energy):
    # D(t) = D0 + t*(D1-D0-energy) + t^2*energy.
    a,b,c=np.broadcast_arrays(energy,d1-d0-energy,d0)
    scale=np.maximum.reduce([np.abs(a),np.abs(b),np.abs(c),np.full_like(a,1e-30)])
    a,b,c=a/scale,b/scale,c/scale
    curved=np.abs(a)>1e-12
    disc=b*b-4*a*c
    real=curved&(disc>=0)
    q=-.5*(b+np.copysign(np.sqrt(np.maximum(0,disc)),b))
    x=np.divide(q,a,out=np.zeros_like(c),where=real)
    y=np.divide(c,q,out=x.copy(),where=real&(q!=0))
    linear=(~curved)&(np.abs(b)>1e-12)
    x=np.divide(-c,b,out=x,where=linear)
    x=np.where((real|linear)&(x>0)&(x<1),x,1)
    y=np.where(real&(y>0)&(y<1),y,1)
    edges=np.stack((np.zeros_like(x),np.minimum(x,y),np.maximum(x,y),np.ones_like(x)),-1)
    t=(edges[...,1:]+edges[...,:-1])/2
    return np.diff(edges,axis=-1),np.sign((a[...,None]*t+b[...,None])*t+c[...,None])


@torch.no_grad()
def audit(task,bank):
    ids,h,pre,actions,y,physical=bank
    model=model_for(task,pre.shape[-1]//5).eval()
    p=rollout(model,h,pre,actions).double()
    y=y.double()
    a,b,g=np.array(list(permutations(range(y.shape[1]),3))).T
    predicted=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
    observed=(y[:,:,None]-y[:,None]).square().mean(-1).numpy()
    errors=(p-y).square().mean(-1).numpy()
    x=predicted[:,a,g]-predicted[:,b,g]
    factual=observed[:,a,g]-predicted[:,b,g]
    end=observed[:,a,g]-observed[:,b,g]
    truth=physical[:,a,g]-physical[:,b,g]
    diameter=np.ptp(physical,axis=(1,2))[:,None]
    mask=(diameter>1e-10)&(np.abs(truth)>.01*diameter)
    truth=np.sign(truth)
    widths,sign=intervals(x,end,errors[:,a]-errors[:,b])
    accuracy=lambda s:(1+np.sign(s)*truth)/2
    initial=accuracy(x)
    changed=x*factual<0
    agreement=(x*end>0)
    bad_time=(widths*(sign*np.sign(x)[...,None]<0)).sum(-1)
    mid=(p+y)/2
    mid_cost=(mid[:,:,None]-y[:,None]).square().mean(-1).numpy()
    np.testing.assert_allclose((x+end)/2-(errors[:,a]-errors[:,b])/4,
                               mid_cost[:,a,g]-mid_cost[:,b,g],rtol=1e-8,atol=1e-12)
    vals=dict(initial=initial,one=accuracy(factual),both=accuracy(end),cross=changed,
              helpful=changed&(factual*truth>0),harmful=changed&(factual*truth<0),
              latent_helpful=changed&(factual*end>0),agreed=agreement,
              detour=agreement&(bad_time>1e-8),detour_time=bad_time*agreement,
              midpoint=accuracy(mid_cost[:,a,g]-mid_cost[:,b,g]))
    # Repairing only a leaves exactly E_b for the pair. Give the other two schedules
    # that same squared-error budget, separately for each ordered pair.
    ea,eb=errors[:,a],errors[:,b]
    common=1-np.sqrt(eb/np.maximum(ea+eb,1e-30))
    ra,rb=np.sqrt(ea),np.sqrt(eb)
    lo,hi=np.zeros_like(ra),np.maximum(ra,rb)
    for _ in range(40):
        length=(lo+hi)/2
        need=np.maximum(ra-length,0)**2+np.maximum(rb-length,0)**2
        lo,hi=np.where(need>eb,length,lo),np.where(need>eb,hi,length)
    distance=(lo+hi)/2
    ta=np.minimum(1,distance/np.maximum(ra,1e-30))
    tb=np.minimum(1,distance/np.maximum(rb,1e-30))
    def moved(cost,actual,energy,t):
        return (1-t)*cost+t*actual-t*(1-t)*energy
    for label,sa,sb in [('sync',common,common),('equal_length',ta,tb)]:
        np.testing.assert_allclose((1-sa)**2*ea+(1-sb)**2*eb,eb,rtol=1e-8,atol=1e-10)
        after=moved(predicted[:,a,g],observed[:,a,g],ea,sa)-moved(predicted[:,b,g],observed[:,b,g],eb,sb)
        vals[label]=accuracy(after)
    return dict(ids=[int(i) for i in ids],count=mask.sum(1).tolist(),
                totals={k:(v*mask).sum(1).tolist() for k,v in vals.items()})


def weights(p,y,rival,goals):
    # Fraction of an affine score correction needed to reverse the current choice.
    p,y,rival,goals=[v.detach().double() for v in (p,y,rival,goals)]
    gap=lambda v:((v-rival)[:,None]*(v[:,None]+rival[:,None]-2*goals)).mean(-1)
    before,after=gap(p),gap(y)
    changed=before*after<0
    fraction=before.abs()/(before.abs()+after.abs()).clamp_min(1e-30)
    return (changed*fraction).mean(1).to(dtype=torch.float32),changed.float().mean(1)


if __name__=='__main__':
    torch.set_num_threads(1)
    task=sys.argv[1]
    out={k:audit(task,b) for k,b in [('eight',shared(task)),('twelve',native_bank(task))]}
    assert set(out['eight']['ids']).isdisjoint(out['twelve']['ids'])
    (HERE/f'decision-path-{task}.json').write_text(json.dumps(out,allow_nan=False))
