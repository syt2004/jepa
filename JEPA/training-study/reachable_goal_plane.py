"""Compare action rankings after projecting forecasts to a common plane of reachable goals."""
import itertools
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, ROOT, panel, model_for
from trace_offset import test_sets
from witness_switch import pair_metrics


def plane(points,rank=None):
    origin=points.mean(1,keepdim=True)
    _,s,v=torch.linalg.svd(points-origin,full_matrices=False)
    rank=min(points.size(1)-1,points.size(2),rank or points.size(1))
    axes=v[:,:rank]*(s[:,:rank,None]>1e-8*s[:,:1,None].clamp_min(1e-9))
    return origin,axes


def project(p,origin,axes):
    return origin+((p-origin)@axes.transpose(1,2))@axes


def equal_radius(p,projected,radius=None):
    normal=p-projected
    size=normal.norm(dim=-1,keepdim=True)
    if radius is None:
        radius=size.square().mean(1,keepdim=True).sqrt()
    return projected+radius*normal/size.clamp_min(1e-14)


def score(p,y,d):
    cost=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
    return pair_metrics(cost,d)


def decision_changes(before,after,truth):
    k=before.shape[1]
    idx=np.array([(i,j,g,h) for i,j in itertools.combinations(range(k),2)
                  for g,h in itertools.combinations([v for v in range(k) if v not in (i,j)],2)]).T
    i,j,g,h=idx
    def gap(v):
        return np.stack((v[:,j,g]-v[:,i,g],v[:,j,h]-v[:,i,h]),-1)
    expected=gap(truth)
    eligible=(expected.prod(-1)<0)&(np.abs(expected).min(-1)>.01)
    left,right=np.sign(gap(before)),np.sign(gap(after))
    def hits(s):
        return ((1+s*np.sign(expected))/2).prod(-1)
    delta=hits(right)-hits(left)
    return {s:(v*eligible).sum(1).tolist() for s,v in
            [('changed',(left!=right).any(-1)),('gained',np.maximum(0,delta)),('lost',np.maximum(0,-delta))]}


def local_goals(prev,actions,query,prefix,ends,count=16):
    # One nearest prefix per independent training episode. For a future
    # candidate the common support is fixed before choosing the next action.
    d=torch.cdist(query.flatten(1),prev.flatten(2).flatten(0,1)).square()
    a=torch.cdist(prefix.flatten(1),actions.flatten(2).flatten(0,1)).square()
    d=d/d.mean(1,keepdim=True).clamp_min(1e-12)+a/a.mean(1,keepdim=True).clamp_min(1e-12)
    val,t=d.reshape(len(query),*prev.shape[:2]).min(2)
    episodes=val.topk(count,largest=False).indices
    ix=t.gather(1,episodes)
    return query[:,-1:]+ends[episodes,ix]-prev[episodes,ix,-1]


def aggregate_split(p,y,d):
    # Exactly four excluded outcomes form the evaluation panel. Two candidates
    # and two other goals are evaluated by pair_metrics within those four.
    n,k=y.shape[:2]
    result={}
    count=0
    for test in itertools.combinations(range(k),4):
        held=list(test)
        train=[i for i in range(k) if i not in held]
        if not train:
            continue
        origin,axes=plane(y[:,train])
        yp=y[:,held]
        qp=p[:,held]
        dd=d[:,held][:,:,held]
        pp=project(qp,origin,axes)
        # Fix the common radius using support candidates only, before observing
        # the evaluated pair and goals. Their true outcomes are never consulted.
        support=p[:,train]
        radius=(support-project(support,origin,axes)).square().sum(-1).mean(1)[:,None,None].sqrt()
        shell=equal_radius(qp,pp,radius)
        for name,x in [('native',qp),('disjoint',pp),('shell',shell),('disjoint_reflect',2*pp-qp)]:
            stats=score(x,yp,dd)
            dest=result.setdefault(name,{key:np.zeros(n) for key in ('correct','trials')})
            for key in dest:
                dest[key]+=stats[key]
        count+=1
    return {k:{a:b.tolist() for a,b in v.items()} for k,v in result.items()},count


@torch.inference_mode()
def run(task):
    parts=[panel(task,ROOT/s/task/'observations.npz') for s in ('prospective','timing','replication')]
    z,u=[torch.cat([p[i] for p in parts]).double() for i in (0,1)]
    ids=np.concatenate([p[2] for p in parts])
    prev=z.unfold(1,4,1).transpose(2,3)[:,:,:2]
    action=u.unfold(1,3,1).transpose(2,3)[:,:,:2]
    ends=z[:,3:]
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    out={'train':ids.tolist(),'panels':{}}
    for tag,(groups,h,pre,branches,y,d) in test_sets(task,set(ids)).items():
        n,k=branches.shape[:2]
        y=y.double()
        mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1:]
        ctx=torch.cat((h[:,:2],mid),1).repeat_interleave(k,0)
        commands=torch.cat((pre.repeat_interleave(k,0),branches.flatten(0,1)[:,None]),1)
        p=m.predict(ctx,m.action_encoder(commands))[:,-1].reshape_as(y).double()
        origin,axes=plane(y)
        pp=project(p,origin,axes)
        pen=(p-pp).square().mean(-1)
        def cost(v):return (v[:,:,None]-y[:,None]).square().mean(-1)
        torch.testing.assert_close(cost(p)-cost(pp),pen[:,:,None].expand(-1,-1,k),atol=1e-8,rtol=1e-7)
        torch.testing.assert_close(cost(p),cost(2*pp-p),atol=1e-8,rtol=1e-7)
        ring=equal_radius(p,pp)
        torch.testing.assert_close(cost(ring)-cost(pp),pen.mean(1)[:,None,None].expand(-1,k,k),atol=1e-8,rtol=1e-7)
        metric=pair_metrics(cost(p).numpy(),d)
        row={'ids':groups,'native':metric,'all_goals':score(pp,y,d),'all_goals_reflect':score(2*pp-p,y,d),
             'wrong_penalty':pair_metrics((cost(p)-pen.roll(1,1)[:,:,None]).numpy(),d),
             'normal_fraction':((p-pp).square().sum((1,2))/(p-y).square().sum((1,2)).clamp_min(1e-20)).tolist()}
        row['decision_changes']=decision_changes(cost(p).numpy(),cost(pp).numpy(),d)
        row['mean_penalty']=pen.mean(1).tolist()
        row['penalty_spread']=pen.std(1,unbiased=False).tolist()
        row['held_goals'],row['folds']=aggregate_split(p,y,d)
        np.testing.assert_allclose(row['held_goals']['native']['correct'],metric['correct'])
        np.testing.assert_array_equal(row['held_goals']['native']['trials'],metric['trials'])
        neighbors=local_goals(prev,action,h[:,:2].double(),pre.double(),ends)
        center,basis=plane(neighbors,rank=4)
        corrected=project(p,center,basis)
        for name,q in [('logs',corrected),('logs_shell',equal_radius(p,corrected)),('wrong_plane',project(p,center,basis.roll(1,0))),
                       ('logs_reflect',2*corrected-p),('diverse_actions',p-p.mean(1,keepdim=True)+center)]:
            row[name]=score(q,y,d)
        out['panels'][tag]=row
    (HERE/f'reachable-goal-plane-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
