"""Test the *writer-only* gradient of the proposed loss against held action contrasts."""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from interaction_residual import contrast, between_groups
from interaction_residual_native import bias
from method_pilot import HERE, ROOT, model_for, panel
from trace_offset import test_sets


def writer(m,h,a):
    feat=collect(m,h[:,:2],a[:,:2]).float()
    mid=m.pred_proj.net[-1](feat)
    return mid,torch.cat((feat.double(),torch.ones_like(feat[:,:1],dtype=torch.double)),1)


def back(m,h,a,mid,weights):
    var=mid.detach().requires_grad_()
    q=m.predict(torch.cat((h[:,:2],var[:,None]),1),a)[:,-1]
    return [torch.autograd.grad(q,var,w.to(q),retain_graph=j+1<len(weights))[0].detach().double()
            for j,w in enumerate(weights)]


def run(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=[torch.cat([p[i] for p in parts]) for i in (0,1)]
    ids=np.concatenate([p[2] for p in parts])
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    controls=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    a=m.action_encoder(controls)
    mid,feat=writer(m,x,a)
    y=m.predict(torch.cat((x[:,:2],mid[:,None]),1),a)[:,-1]-x[:,3]
    errors=(mid-x[:,2]).double()
    key=torch.cat([v.double()/v.shape[1]**.5 for v in (x[:,:2].flatten(1),controls[:,:2].flatten(1))],1)
    halves=torch.randperm(len(z),generator=torch.Generator().manual_seed(2962)).chunk(2)
    grads=[]
    for group in halves:
        directions={}
        for support,query in [group.chunk(2),group.chunk(2)[::-1]]:
            support=(support[:,None]*3+torch.arange(3)).flatten()
            for times in range(3):
                for rows in query.chunk(2):
                    ix=rows*3+times
                    e=bias(key[support],errors[support],key[ix])
                    basis=contrast(e,controls[ix,2])
                    cross=between_groups(basis,rows)
                    weights=[y[ix].double(),cross@y[ix].double(),cross.roll((1,1),(0,1))@y[ix].double()]
                    updates=back(m,x[ix],a[ix],mid[ix],weights)
                    for label,g in zip(('ordinary','extra','foreign'),updates):
                        dz=g.T@feat[ix]/(3*len(group))
                        directions[label]=directions.get(label,0)+dz
        grads.append(directions)
    dot=lambda a,b:(a*b).sum()
    cosine=lambda a,b:float(dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-20))
    pack={'ids':ids.tolist(),'half_cos':{k:cosine(grads[0][k],grads[1][k]) for k in grads[0]},'panels':{}}
    avg={k:(grads[0][k]+grads[1][k])/2 for k in grads[0]}
    ordinary=avg['ordinary']
    avg['unique']=avg['extra']-ordinary*dot(ordinary,avg['extra'])/dot(ordinary,ordinary).clamp_min(1e-20)
    pack['extra_fraction']=float(avg['extra'].norm()/ordinary.norm().clamp_min(1e-20))
    pack['unique_fraction']=float(avg['unique'].norm()/avg['extra'].norm().clamp_min(1e-20))
    for label,(test,h,prefix,options,end,_) in test_sets(task,set(ids)).items():
        n,k=options.shape[:2]
        a0=m.action_encoder(prefix)
        mid,f=writer(m,h,a0)
        cmd=torch.cat((prefix.repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
        ac=m.action_encoder(cmd)
        rep=h.repeat_interleave(k,0)
        mp=mid.repeat_interleave(k,0)
        q=m.predict(torch.cat((rep[:,:2],mp[:,None]),1),ac)[:,-1].reshape_as(end)
        err=q-end
        force=(err-err.mean(1,keepdim=True)).flatten(0,1)
        g=back(m,rep,ac,mp,[force])[0].reshape(n,k,-1).mean(1)
        # Each start's exact directional derivative up to the same positive 2/D.
        # Normalize source directions to equal Frobenius norm. A positive value
        # lowers held loss to first order under a negative training-gradient step.
        values={s:((f@(v/v.norm().clamp_min(1e-20)).T)*g).sum(1).tolist() for s,v in avg.items()}
        direction=(f@(ordinary/ordinary.norm().clamp_min(1e-20)).T).float()
        step=float(.001*mid.square().mean().sqrt()/direction.square().mean().sqrt().clamp_min(1e-12))
        def risk(offset):
            perturbed=(mid+offset*direction).repeat_interleave(k,0)
            pred=m.predict(torch.cat((rep[:,:2],perturbed[:,None]),1),ac)[:,-1].reshape_as(end)
            e=(pred-end).double()
            return (e-e.mean(1,keepdim=True)).square().mean()
        finite=float((risk(step)-risk(-step))/(2*step))
        exact=2*np.mean(values['ordinary'])/end.shape[-1]
        pack['panels'][label]={'ids':test,'descent':values,'derivative_check':[finite,exact]}
    (HERE/f'interaction-writer-gradient-{task}.json').write_text(json.dumps(pack,allow_nan=False))
    print(task,pack['half_cos'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for t in sys.argv[1:]:
        run(t)
