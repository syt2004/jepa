"""Test whether a violated real-state linear relation identifies a useful correction on unseen rollouts."""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from forecast_rotation import branch,training_data
from method_pilot import HERE,SEEDS,model_for
from native_twelve_geometry import native_bank
from prefix_news_probe import ratios
from state_mean_readout import select
from trace_offset import test_sets
from witness_switch import pair_metrics


def fit_axes(z,axis):
    x = z.reshape(-1,z.shape[-1])
    train,valid = x[:len(x)*2//3],x[len(x)*2//3:]
    def separate(t):
        s = t@axis
        return t-s[:,None]*axis,s[:,None]
    a,b = separate(train)
    c,d = separate(valid)
    w,bias = select(a,b,c,d)
    n = axis - (w[:,0]-(axis@w[:,0])*axis)
    n = n/n.norm()
    _,_,v = torch.linalg.svd(x-x.mean(0),full_matrices=False)
    return {'constraint':n,'state_low':v[-1],'state_high':v[0],'mean':axis},x.mean(0)


@torch.no_grad()
def run(task):
    ids,z,u = training_data(task,set())
    panels = test_sets(task,set())
    panels['twelve'] = native_bank(task)
    assert all(set(ids).isdisjoint(p[0]) for p in panels.values())
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    axis = torch.ones(z.shape[-1],dtype=torch.double)/z.shape[-1]**.5
    pred = torch.stack([m.predict(z[:,t:t+2],m.action_encoder(u[:,t:t+2]))[:,-1] for t in range(3)],1).double()
    target = z[:,2:5].double()
    pred_test = {k:m.predict(h[:,:2],m.action_encoder(a))[:,-1].double() for k,(_,h,a,cmd,y,phys) in panels.items()}
    scores = {k:{} for k in panels}
    losses = {k:{} for k in panels}
    defect = {k:[] for k in panels}
    coeffs = []
    for seed in SEEDS:
        perm = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        axes,center = fit_axes(z[perm[:48]].double(),axis)
        fit,cal = perm[48:96],perm[96:]
        x = pred[fit].flatten(0,1)-center
        e = (target-pred)[fit].flatten(0,1)
        # Supervised rank-one ridge reduced-rank regression on the same predicted states.
        left,s,right = torch.linalg.svd(x,full_matrices=False)
        lam = .03*s[0].square()
        whitened = (s/(s.square()+lam).sqrt())[:,None]*(left.T@e)
        rv = torch.linalg.svd(whitened,full_matrices=False)[2][0]
        nr = right.T@((s/(s.square()+lam))*(left.T@(e@rv)))
        axes['supervised'] = nr/nr.norm()
        changes = {'native':(axis,torch.zeros_like(axis))}
        for key,n in axes.items():
            values = x@n
            k = values@e/values.square().sum().clamp_min(1e-16)
            changes[key] = n,k
        n = axes['constraint']
        # Both changes satisfy exactly the same learned relation. One lies in the architectural null.
        changes['fix_invisible'] = n,-axis/(n@axis)
        changes['shortest'] = n,-n
        coeffs.append({})
        for name,(n,k) in changes.items():
            if name in ('native','fix_invisible','shortest'):
                strength = 1.
            else:
                change = ((pred[cal]-center)@n)[:,:,None]*k
                strength = min((0.,.5,1.),key=lambda f:float((pred[cal]+f*change-target[cal]).square().mean()))
            coeffs[-1][name] = strength
            for tag,(_,h,a,cmd,y,phys) in panels.items():
                p = pred_test[tag]
                value = (p-center)@n
                repaired = p+strength*value[:,None]*k
                if name in ('fix_invisible','shortest'):
                    torch.testing.assert_close((repaired-center)@n,torch.zeros_like(value),atol=1e-8,rtol=0)
                yp = branch(m,h,a,cmd,repaired.float()).double()
                error = yp-y
                c = (yp[:,:,None]-y[:,None].double()).square().mean(-1)
                scores[tag].setdefault(name,[]).append(pair_metrics(c.numpy(),phys))
                losses[tag].setdefault(name,[]).append(error.square().mean((1,2)).numpy())
                if h.shape[1]>=3 and name=='constraint':
                    real = (h[:,2].double()-center)@n
                    defect[tag].append((value.square().numpy(),real.square().numpy()))
    out = {'calibration':coeffs,'panels':{}}
    for tag,rows in scores.items():
        means = {k:np.mean(v,0) for k,v in losses[tag].items()}
        res = {'ids':panels[tag][0],'physical':{k:summarize(rows,k)['constraint'] for k in rows},
               'end_mse':{k:ratios(100*(v-means['constraint']),means['native']) for k,v in means.items()},
               'each_vs_native':{k:ratios(100*(means['native']-v),means['native']) for k,v in means.items()}}
        if defect[tag]:
            forecast,observed = [np.mean(col,0) for col in zip(*defect[tag])]
            res['forecast_over_real_defect'] = ratios(forecast,observed)
        out['panels'][tag] = res
    (HERE/f'state-constraint-repair-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['panels']['shared']['forecast_over_real_defect'],out['panels']['twelve']['physical']['native'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
