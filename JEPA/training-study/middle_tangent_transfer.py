"""Blind action transfer at exactly equal middle loss and exactly equal intervention length."""
import json
import sys
import numpy as np
import torch
from torch.nn.functional import normalize

from action_gradient_transfer import gradients, summarize
from action_plane_summary import summarize as accuracy
from method_pilot import HERE, model_for
from middle_gradient_remainder import read
from trace_offset import test_sets
from witness_switch import pair_metrics


def run(task, potential=False):
    grids = test_sets(task,set())
    model = model_for(task,grids['natural'][3].shape[-1]//5).eval().requires_grad_(False)
    if potential:
        from angular_potential import fit
        used,matrix,shuffle,coef,mean,ridges = fit(task,model)
        grids = test_sets(task,used)
    out = {}
    for panel,(ids,h,prefix,opts,y,dist) in grids.items():
        with torch.no_grad():
            p = model.predict(h[:,:2],model.action_encoder(prefix))[:,-1]
        z = h[:,2].double()
        e = p.double()-z
        radius = e.norm(dim=1)
        normal = normalize(e,dim=1)[:,None]
        def tangent(v):
            return v-(v*normal).sum(2,keepdim=True)*normal
        g,_ = gradients(model,h,prefix,opts,p,y)
        truth,_ = gradients(model,h,prefix,opts,h[:,2],y)
        g, truth = tangent(g),tangent(truth)
        n,k,d = g.shape
        query = (g.sum(1,keepdim=True)-g)/(k-1)
        proxy = tangent(g.roll(1,0))
        candidates = dict(ordinary=g, true_frame=truth, remainder=g-truth, foreign=proxy, oracle=query)
        if potential:
            def field(a):
                return tangent((e@a)[:,None]).expand_as(g)
            learned = field(matrix)
            wrong = field(shuffle)
            linear = field(coef)
            constant = tangent(mean.expand_as(g))
            def bisect(v):
                return normalize(g,dim=2)+normalize(v,dim=2)
            candidates = dict(ordinary=g, oracle=query, potential=learned, pooled=constant, linear=linear,
                              bisector=bisect(learned), wrong=bisect(wrong), simple=bisect(linear),
                              constant_bisector=bisect(constant))
        cosine = {key:(normalize(v,dim=2)*normalize(query,dim=2)).sum(2)
                  for key,v in candidates.items()}
        angles = {}
        for key,c in cosine.items():
            cap = radius[:,None]*query.norm(dim=2)
            angles[key] = summarize((c*cap).mean(1),cap.mean(1))
        # The repair direction from action zero never sees any of the scored successors.
        # Both signs have identical current-frame error and displacement, including for oracle.
        theta = .05
        pre = h[:,:2].repeat_interleave(k-1,0)
        enc = model.action_encoder(torch.cat((prefix.repeat_interleave(k-1,0),opts[:,1:].reshape(-1,1,opts.shape[-1])),1))
        @torch.no_grad()
        def forecast(mid):
            v = mid.float().repeat_interleave(k-1,0)
            q = torch.cat([read(model,pre[ix],enc[ix],v[ix]) for ix in torch.arange(len(v)).split(48)])
            return q.reshape(n,k-1,d).double()
        def mse(q):
            return (q-y[:,1:].double()).square().mean((1,2))
        def physical(q):
            costs = (q[:,:,None]-y[:,None,1:].double()).square().mean(-1)
            return [pair_metrics(costs.numpy(),dist[:,1:,1:])]
        risks = {}
        native = forecast(p)
        phys = {'native':physical(native)}
        for key,v in candidates.items():
            t = normalize(v[:,0],dim=1)
            assert torch.allclose(t.norm(dim=1),torch.ones_like(radius),atol=1e-8)
            along = e*np.cos(theta)
            across = t*(radius*np.sin(theta))[:,None]
            better,worse = z+along-across,z+along+across
            for point in (better,worse):
                torch.testing.assert_close((point-z).norm(dim=1),radius)
                torch.testing.assert_close((point-p).norm(dim=1),2*np.sin(theta/2)*radius)
            preferred = forecast(better)
            risks[key] = (mse(preferred),mse(forecast(worse)))
            phys[key] = physical(preferred)
        baseline = mse(native)
        result = {}
        for key,(preferred,reverse) in risks.items():
            result[key] = dict(mirror=summarize(reverse-preferred,baseline),
                               vs_native=summarize(baseline-preferred,baseline),
                               vs_ordinary=summarize(risks['ordinary'][0]-preferred,baseline))
        out[panel] = dict(starts=ids, k=k, angle=theta, first_order=angles, finite=result)
        out[panel]['physical'] = {ref:accuracy(phys,ref) for ref in ('native','ordinary')}
        if potential:
            cap = radius[:,None]*query.norm(dim=2)
            out[panel]['fitted_ridge'] = ridges
            out[panel]['vs_controls'] = {key:dict(
                linear=summarize(((cosine['bisector']-cosine[key])*cap).mean(1),cap.mean(1)),
                finite=summarize(risks[key][0]-risks['bisector'][0],baseline))
                for key in ('ordinary','wrong','simple','constant_bisector')}
    stem = 'middle-angular-potential' if potential else 'middle-tangent-transfer'
    (HERE/f'{stem}-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,out['natural']['first_order'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for name in ('cube','reacher','pusht','tworooms'):
        run(name, '--potential' in sys.argv[1:])
