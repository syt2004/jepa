"""Same dynamics in invertible charts: compare both LeWM training terms and native goal decisions."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import training_data
from goal_log_odds import rollout
from image_slice_evidence import triples
from method_pilot import HERE, model_for
from module import SIGReg
from trace_offset import test_sets
from witness_switch import pair_metrics
from action_plane_summary import summarize


def teacher(model,z,u):
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    a=u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    p=model.predict(x[:,:3],model.action_encoder(a)).reshape(len(z),3,3,-1)
    return p,x.reshape(len(z),3,4,-1)


class Twist:
    def __init__(self,p,x):
        diff=(x[:,:,1:]-x[:,:,:-1]).flatten(0,2).double()
        err=(p-x[:,:,1:]).flatten(0,2).double()
        d=err.shape[-1]
        gram=err.T@err
        l=torch.linalg.cholesky(gram+torch.eye(d,dtype=gram.dtype)*gram.trace()/d)
        w=torch.linalg.solve_triangular(l,diff.T,upper=False)
        _,vec=torch.linalg.eigh(w@w.T)
        axis=torch.linalg.solve_triangular(l.T,vec[:,-1:],upper=True)[:,0]
        axis=axis/axis.norm()
        unit=torch.zeros_like(axis)
        unit[0]=1
        direction=axis-unit
        self.basis=torch.eye(d,dtype=gram.dtype)-2*torch.outer(direction,direction)/direction.square().sum()
        s=x.double()@axis
        self.mean,self.sd=s.mean(),s.std().clamp_min(1e-8)

    def __call__(self,z,alpha,fixed=False):
        v=z.double()@self.basis
        a=torch.zeros_like(v[...,:1])+alpha if fixed else alpha*(v[...,:1]-self.mean)/self.sd
        left,right=v[...,1:-1:2],v[...,2:-1:2]
        xy=torch.stack((a.cos()*left-a.sin()*right,a.sin()*left+a.cos()*right),-1)
        rotated=torch.cat((v[...,:1],xy.flatten(-2),v[...,-1:]),-1)
        return (rotated@self.basis.T).to(z)


def sigmoid_stat(z,seeds):
    # Use LeWM's actual projection count, quadrature and within-batch averaging.
    sig=SIGReg()
    stats=[]
    for seed in seeds:
        torch.manual_seed(seed)
        stats.append(float(sig(z.transpose(0,1))))
    return np.mean(stats)


def losses(twist,alpha,p,x,seed):
    error=(twist(p,alpha)-twist(x[:,:,1:],alpha)).square().mean()
    # For each episode take its first four-frame window. Do not count overlaps as batch members.
    return np.array([float(error),sigmoid_stat(twist(x[:,0],alpha),(seed,seed+1))])


@torch.no_grad()
def run(task):
    diag=json.loads((HERE/f'forecast-rotation-{task}.json').read_bytes())
    ids,z,u=training_data(task,set())
    kept=np.isin(ids,diag['train_pool'])
    ids,z,u=ids[kept],z[kept],u[kept]
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    p,x=teacher(m,z,u)
    order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(391571))
    fit,val,test=order[:64],order[64:88],order[88:]
    chart=Twist(p[fit],x[fit])
    def compare(ix,alpha,seed):
        base=losses(chart,0.,p[ix],x[ix],seed)
        return [[float(a) for a in 100*(losses(chart,s*alpha,p[ix],x[ix],seed)/base-1)] for s in (1,-1)]
    grid={a:compare(val,a,803) for a in (0.,.015625,.03125,.0625,.125,.25,.5,1.)}
    alpha=max(a for a,v in grid.items() if np.max(np.abs(v))<=1.)
    check=compare(test,alpha,1922)
    out={'ids':{'fit':ids[fit].tolist(),'select':ids[val].tolist(),'check':ids[test].tolist()},'angle':alpha,
         'both_signs_calibration_pct':grid,'both_signs_held_pct':check,'panels':{}}
    sets=test_sets(task,set(ids))
    for tag,(groups,h,a,cmd,y,phys) in sets.items():
        pred=rollout(m,h,a,cmd)
        tc=lambda v:chart(v,alpha)
        torch.testing.assert_close(chart(tc(h),-alpha),h,atol=1e-5,rtol=1e-5)
        # Verify actual conjugated model rollout on two steps, including replacement of the middle frame.
        rh=chart(tc(h[:,:2]),-alpha)
        mid=tc(m.predict(rh,m.action_encoder(a))[:,-1:])
        source=torch.cat((tc(h[:,:2]),mid),1).repeat_interleave(cmd.shape[1],0)
        ac=torch.cat((a.repeat_interleave(cmd.shape[1],0),cmd.flatten(0,1)[:,None]),1)
        final=tc(m.predict(chart(source,-alpha),m.action_encoder(ac))[:,-1]).reshape_as(pred)
        torch.testing.assert_close(final,tc(pred),atol=5e-5,rtol=1e-4)
        def cost(z,g):
            return (z.double()[:,:,None]-g.double()[:,None]).square().mean(-1).numpy()
        def moved(v,sign):
            return chart(v,alpha*sign)
        costs={k:cost(moved(pred,s),moved(y,s)) for k,s in [('original',0),('plus',1),('minus',-1)]}
        fixed=cost(chart(pred,1.,True),chart(y,1.,True))
        np.testing.assert_allclose(fixed,costs['original'],rtol=1e-5,atol=8e-7)
        i,j,g=triples(y.shape[1])
        elig=np.abs(phys[:,j,g]-phys[:,i,g])>.01
        pref={k:np.sign(c[:,j,g]-c[:,i,g]) for k,c in costs.items()}
        n=elig.sum(1)
        flips=((pref['plus']!=pref['minus'])&elig).sum(1)
        w=np.random.default_rng(396050).multinomial(len(n),np.full(len(n),1/len(n)),5000)
        ci=np.quantile(100*(w@flips)/(w@n).clip(min=1),[.025,.975])
        out['panels'][tag]={'groups':groups,'eligible':int(n.sum()),'flips':int(flips.sum()),
               'flip_pct':[float(100*flips.sum()/n.sum()),*ci.tolist()],
               'accuracy':summarize({k:[pair_metrics(v,phys)] for k,v in costs.items()},'original')}
    (HERE/f'latent-twist-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,alpha,check,out['panels']['natural']['flip_pct'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
