"""Can a length-preserving correction learned from ordinary logs improve native action choices?"""
import json
import sys

import numpy as np
import torch

from action_plane_summary import summarize
from goal_log_odds import rollout
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics


def training_data(task, exclude):
    clips = [panel(task, ROOT / k / task / 'observations.npz') for k in ('prospective','timing','replication')]
    ids = np.concatenate([s[2] for s in clips])
    assert len(set(ids)) == len(ids)
    keep = ~np.isin(ids,list(exclude))
    z, u = (torch.cat([s[i] for s in clips])[keep] for i in (0,1))
    return ids[keep], z, u


def steps(model,z,u):
    x = z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    raw = u.unfold(1,3,1).transpose(2,3).flatten(0,1)
    ac = model.action_encoder(raw)
    mid = model.predict(x[:,:2],ac[:,:2])[:,-1]
    to_log = lambda t:t.reshape(len(z),-1,t.shape[-1]).double()
    return to_log(mid-x[:,1]),to_log(x[:,2]-x[:,1])


def matrix(x,y,kind,penalty):
    x,y=x.flatten(0,1),y.flatten(0,1)
    gram = x.T @ x
    eye = torch.eye(x.shape[-1],dtype=x.dtype)
    lam = penalty * gram.trace() / len(eye)
    cross = x.T @ y
    if kind=='affine_linear':
        return eye+torch.linalg.solve(gram+lam*eye,cross-gram)
    left,_,right=torch.linalg.svd(cross+lam*eye)
    # Proper rotations only. Allow no reflections, even if one direction is poorly sampled.
    last=torch.linalg.det(left@right).sign()
    left=left.clone()
    left[:,-1]*=last
    rot=left@right
    torch.testing.assert_close(rot@rot.T,eye,rtol=1e-10,atol=1e-10)
    return rot


def select(x,y,fit,val,kind):
    eye=torch.eye(x.shape[-1],dtype=x.dtype)
    scores=[(float((x[val]-y[val]).square().mean()),None,eye)]
    for alpha in (.1,1.,10.,100.):
        m=matrix(x[fit],y[fit],kind,alpha)
        scores.append((float((x[val]@m-y[val]).square().mean()),alpha,m))
    _,alpha,m=min(scores,key=lambda v:v[0])
    return m,alpha


def apply_rotation(x,anchor,rot):
    return anchor+((x-anchor).double()@rot).to(x)


def branch(model,h,pre,options,mid):
    n,k=options.shape[:2]
    ctx=torch.cat((h[:,:2],mid[:,None]),1).repeat_interleave(k,0)
    raw=torch.cat((pre.repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
    return model.predict(ctx,model.action_encoder(raw))[:,-1].reshape(n,k,-1)


def score(p,y,d):
    gap=p.double()[:,:,None]-y.double()[:,None]
    ans=pair_metrics(gap.square().mean(-1).numpy(),d)
    ans['mse']=(p-y).square().mean((1,2)).tolist()
    return ans


@torch.no_grad()
def run(task):
    tests=test_sets(task,set())
    with np.load(HERE/f'tick-pixels-{task}.npz') as f:
        tick_ids=f['ids']
    exclude=set(tick_ids).union(*(v[0] for v in tests.values()))
    if task=='reacher':
        with np.load(HERE/'reacher-appearance-field.npz') as f:
            exclude.update(f['fit'])
    ids,z,u=training_data(task,exclude)
    m=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    x,y=steps(m,z,u)
    out={'train_pool':ids.tolist(),'held':{k:v[0] for k,v in tests.items()},'seed':{}}
    evidence={}
    for seed in SEEDS:
        perm=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
        nfit,nval=int(.6*len(z)),int(.2*len(z))
        fit,val,held=perm[:nfit],perm[nfit:nfit+nval],perm[nfit+nval:]
        r,reg=select(x,y,fit,val,'rotate')
        lin,lr=select(x,y,fit,val,'affine_linear')
        shuffled=y.clone()
        shuffled[fit]=y[fit].roll(1,0)
        placebo=matrix(x[fit],shuffled[fit],'rotate',reg) if reg is not None else r
        v=x[held]
        torch.testing.assert_close((v@r-v).norm(dim=-1),(v@r.T-v).norm(dim=-1))
        true=y[held]
        err=lambda p:(p-true).square().mean((1,2))
        row={'fit':ids[fit].tolist(),'val':ids[val].tolist(),'test':ids[held].tolist(),'ridge':[reg,lr],
             'raw_mse':{k:t.tolist() for k,t in {'native':err(v),'rotate':err(v@r),'opposite':err(v@r.T),'linear':err(v@lin)}.items()}}
        for tag,(_,h,pre,actions,goals,phys) in tests.items():
            mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
            anchor=h[:,1]
            native=branch(m,h,pre,actions,mid)
            torch.testing.assert_close(native,rollout(m,h,pre,actions),atol=1e-5,rtol=1e-5)
            read=lambda w:branch(m,h,pre,actions,apply_rotation(mid,anchor,w))
            p=read(r)
            ending=apply_rotation(native,mid[:,None],r)
            all_rot=lambda t:apply_rotation(t,mid[:,None],r)
            # The same rigid transformation on the action menu and goals leaves every cost intact.
            before=(native.double()[:,:,None]-goals.double()[:,None]).square().mean(-1)
            after=(all_rot(native).double()[:,:,None]-all_rot(goals).double()[:,None]).square().mean(-1)
            torch.testing.assert_close(before,after,atol=5e-7,rtol=1e-5)
            variants={'native':native,'reuse':p,'opposite':read(r.T),'shuffled':read(placebo),'linear':read(lin),
                      'terminal':ending,'factual_middle':branch(m,h,pre,actions,h[:,2])}
            for name,pred in variants.items():
                evidence.setdefault(tag,{}).setdefault(name,[]).append(score(pred,goals,phys))
        out['seed'][str(seed)]=row
    out['scores']={}
    for tag,rows in evidence.items():
        out['scores'][tag]={k:summarize(rows,k)['reuse'] for k in rows if k!='reuse'}
        out['scores'][tag]['all_vs_native']=summarize(rows,'native')
        a=np.mean([r['mse'] for r in rows['native']],axis=0)
        b=np.mean([r['mse'] for r in rows['reuse']],axis=0)
        out['scores'][tag]['relative_mse_change_pct']=100*float(b.mean()/a.mean()-1)
    (HERE/f'forecast-rotation-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,len(ids),out['scores']['natural']['native'],out['scores']['natural']['relative_mse_change_pct'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
