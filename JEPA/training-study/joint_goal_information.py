"""Probe a correction from data available before execution, cancelling pose offsets."""
import json
import sys
import numpy as np
import torch
from fork_switch_fit import rollout
from joint_goal_cost import shared_projection
from method_pilot import HERE,model_for
from witness_switch import pair_metrics


@torch.no_grad()
def run(split_seed=2112701,fit_count=100):
    torch.set_num_threads(2)
    with np.load(HERE/'logged-forks-pusht.npz') as f:
        z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
        ids,dist=f['groups'],f['dist']
    model=model_for('pusht',2).eval().requires_grad_(False)
    parts=[rollout(model,s[:,:1].expand_as(s),a) for s,a in zip(z.split(12),u.split(12))]
    head,p=[torch.cat([v[i] for v in parts]).double() for i in (0,1)]
    y=y.double()
    labels={'joint':shared_projection(p,y)-p,'point':y-p}
    test,cal,fit=np.split(np.random.default_rng(split_seed).permutation(len(y)),[60,85])
    fit=fit[:fit_count]
    n,k=p.shape[:2]
    def center(v):
        return v-v.mean(1,keepdim=True)
    def kernel(v):
        v=v.double().reshape(n,k,-1)
        a,b=v.flatten(0,1),v[fit].flatten(0,1)
        ds=torch.cdist(a,b).square()
        typical=ds.reshape(n,k,-1)[fit].median().clamp_min(1e-12)
        return torch.exp(-ds/typical)
    start=kernel(z[:,:1].expand_as(z))
    command=kernel(u)
    kh=kernel(head)
    kp=kernel(p)
    banks={'actions':command,'state_actions':start*command,'native_features':kh,
           'native_end':kp,'combined':(start*command+kh+kp)/3}
    options={key:[('zero',0,torch.zeros_like(p))] for key in labels}
    for name,kernel_data in banks.items():
        # Apply the centering operator to training residuals and both sides of
        # the training kernel, eliminating a free intercept for each pose.
        right=kernel_data.reshape(n*k,len(fit),k)
        right=(right-right.mean(-1,keepdim=True)).reshape(n,k,-1)
        matrix=center(right[fit]).flatten(0,1)
        eig,vec=torch.linalg.eigh((matrix+matrix.T)/2)
        for label,value in labels.items():
            weights=vec.T@center(value[fit]).flatten(0,1)
            for ridge in (.01,.1,1.,10.,100.):
                coef=vec@(weights/(eig.clamp_min(0)[:,None]+ridge))
                fitted=right@coef
                # Unidentifiable global translation fixed by zero fitting mean.
                fitted=fitted-fitted[fit].mean((0,1))
                options[label].append((name,ridge,fitted))
    def score(q,ix):
        cost=(q[:,:,None]-y[ix,None]).square().mean(-1).numpy()
        return pair_metrics(cost,dist[ix])
    out={'fit':ids[fit].tolist(),'cal':ids[cal].tolist(),'test':ids[test].tolist(),'arms':{}}
    for label,opts in options.items():
        target=center(labels[label])
        errs=[float((center(f[cal])-target[cal]).square().sum()) for _,_,f in opts]
        switches=[sum(score(p[cal]+f[cal],cal)['correct']) for _,_,f in opts]
        row={}
        for rule,i in [('contrast',int(np.argmin(errs))),('switch',int(np.argmax(switches)))]:
            name,reg,f=opts[i]
            err=(center(f[test])-target[test]).square().sum((1,2))
            energy=target[test].square().sum((1,2))
            joint_target=center(labels['joint'][test])
            row[rule]={'kernel':name,'ridge':reg,'contrast_explained':float(1-err.sum()/energy.sum()),
                       'joint_explained':float(1-(center(f[test])-joint_target).square().sum()/joint_target.square().sum()),
                       'error':err.tolist(),'energy':energy.tolist(),'score':score(p[test]+f[test],test)}
        out['arms'][label]=row
    out['native']=score(p[test],test)
    name='joint-goal-information' if (split_seed,fit_count)==(2112701,100) else f'joint-goal-information-{split_seed}-{fit_count}'
    (HERE/f'{name}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run(*(int(v) for v in sys.argv[1:]))
