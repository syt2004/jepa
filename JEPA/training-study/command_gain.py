"""Fit one signed correction along a forecast difference available before execution."""
import json
import numpy as np
import torch
from fork_switch_fit import rollout
from joint_goal_cost import shared_projection
from method_pilot import HERE,ROOT,model_for
from action_plane_summary import summarize
from witness_switch import pair_metrics


def reverse_ticks(u):
    return u.unflatten(-1,(5,-1)).flip(-2).flatten(-2)


def fit_scalar(base,goal,v,features,dist,split):
    fit,cal,test=split
    n,k,d=base.shape
    power=v.square().sum(-1)
    denom=power[fit].mean().clamp_min(1e-14)
    weight=power/denom
    keep=power>1e-14
    def score(q,ix):
        c=(q[:,:,None]-goal[ix,None]).square().mean(-1).numpy()
        return pair_metrics(c,dist[ix])
    def gram(x):
        x=x.double().reshape(n,k,-1)
        a=x.flatten(0,1)
        b=x[fit].flatten(0,1)
        ds=torch.cdist(a,b).square()
        scale=ds.reshape(n,k,-1)[fit].median().clamp_min(1e-12)
        return (-ds/scale).exp()
    ks={k:gram(x) for k,x in features.items()}
    # Two competitors use the same features and search budget.
    kernels={'state':ks['start'],'actions':ks['action'],
             'state_actions':ks['start']*ks['action'],'features':ks['features']}
    w=weight[fit].flatten().sqrt()
    pre={}
    for name,g in kernels.items():
        mat=g.reshape(n,k,-1)[fit].flatten(0,1)
        s,vec=torch.linalg.eigh(w[:,None]*mat*w)
        pre[name]=(s.clamp_min(0),vec,g)
    oracle=shared_projection(base,goal)-base
    out={'native':score(base[test],test),'arms':{}}
    for label,delta in [('joint',oracle),('point',goal-base)]:
        dot=(v*delta).sum(-1)
        best=torch.where(keep,dot/power.clamp_min(1e-14),0.)
        safe=lambda f:f.clamp(-2.,2.)
        def apply(f,ix):
            return base[ix]+f[ix,:,None]*v[ix]
        def loss(f,ix):
            return ((f[ix]-best[ix]).square()*weight[ix]).sum()
        avg=dot[fit].sum()/power[fit].sum().clamp_min(1e-14)
        const=avg.expand_as(dot)
        opts=[('zero',0.,torch.zeros_like(dot)),('constant',0.,safe(const))]
        for name,(s,vec,g) in pre.items():
            rhs=vec.T@(w*(best[fit]-avg).flatten())
            for lam in (.01,.1,1.,10.,100.):
                f=(g@(w*(vec@(rhs/(s+lam))))).reshape(n,k)+avg
                opts.append((name,lam,safe(f)))
        err=[float(loss(f,cal)) for _,_,f in opts]
        scoring=[sum(score(apply(f,cal),cal)['correct']) for _,_,f in opts]
        row={'oracle':score(apply(safe(best),test),test),'constant':score(apply(safe(const),test),test),
             'mean_gain':float(avg),'oracle_explained':float((v[test]*best[test,:,None]).square().sum()/delta[test].square().sum().clamp_min(1e-12))}
        for method,ix in [('fit',np.argmin(err)),('switch',np.argmax(scoring))]:
            name,reg,f=opts[ix]
            # Swap gains within the same pose; direction and predictions are untouched.
            floor=loss(torch.zeros_like(f),test)
            per_pose=f.mean(1,keepdim=True).expand_as(f)
            row[method]={'name':name,'penalty':reg,'score':score(apply(f,test),test),
                'explained':float(1-loss(f,test)/floor.clamp_min(1e-12)),
                'wrong_action':score(apply(f.roll(1,1),test),test),
                'pose_only':score(apply(per_pose,test),test)}
        out['arms'][label]=row
    return out


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    with np.load(HERE/'logged-forks-pusht.npz') as f:
        z,y,u=[torch.from_numpy(f[k]) for k in ('start','end','actions')]
        groups,dist=f['groups'],f['dist']
    m=model_for('pusht',2).eval().requires_grad_(False)
    start=z[:,:1].expand_as(z)
    def estimate(a):
        parts=[rollout(m,s,cmd) for s,cmd in zip(start.split(12),a.split(12))]
        return [torch.cat([v[i] for v in parts]).double() for i in (0,1)]
    feat,p=estimate(u)
    with np.load(ROOT/'prospective/pusht/observations.npz') as f:
        zero=torch.from_numpy((-f['mean']/f['sd']).astype('float32')).repeat(5)
    rays={'order':(p-estimate(reverse_ticks(u))[1])/2,'command':p-estimate(zero.expand_as(u))[1],
          'movement':p-start.double()}
    out={}
    for seed in (2112701,991799,370041):
        test,cal,fit=np.split(np.random.default_rng(seed).permutation(len(y)),[60,85])
        out[seed]={'train':groups[fit].tolist(),'cal':groups[cal].tolist(),'test':groups[test].tolist(),'rays':{}}
        for name,ray in rays.items():
            out[seed]['rays'][name]=fit_scalar(p,y.double(),ray,{'start':start,'action':u,'features':feat},dist,(fit,cal,test))
    (HERE/'command-gain-pusht.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run()
