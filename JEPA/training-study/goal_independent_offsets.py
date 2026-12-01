"""Bound physical preference repairs from an arbitrary goal-independent cost offset per action."""
import json
import sys
from itertools import combinations

import numpy as np
import torch

from action_interaction import shared,grid
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank


def threshold(m,s):
    """Best additive offset to m; ties receive half credit."""
    if len(m)==0:
        return 0.,0.
    critical,ix=np.unique(-m,return_inverse=True)
    pad=max(1.,np.ptp(critical))
    opts=np.r_[critical[0]-pad,(critical[:-1]+critical[1:])/2,critical[-1]+pad]
    scores=np.r_[(s<0).sum(),(s<0).sum()+np.cumsum(np.bincount(ix,weights=s))]
    current=np.sum((1+s*np.sign(m))/2)
    if current>=scores.max():
        return 0.,float(current)
    winners=np.flatnonzero(scores==scores.max())
    j=winners[np.argmin(abs(opts[winners]))]
    return opts[j],scores[j]


def shared_bias(k,a,b,margin,labels):
    def merit(bias):
        return np.sum((1+labels*np.sign(margin+bias[a]-bias[b]))/2)
    best=np.zeros(k)
    valid=np.union1d(a,b)
    for ordering in (valid,valid[::-1],np.random.default_rng(327).permutation(valid)):
        bias=np.zeros(k)
        for _ in range(16):
            old=merit(bias)
            for j in ordering:
                active=(a==j)|(b==j)
                sign=np.where(a[active]==j,1.,-1.)
                raw=margin[active]+bias[a[active]]-bias[b[active]]
                step,_=threshold(raw*sign,labels[active]*sign)
                bias[j]+=step
            if merit(bias)<=old:
                break
        if merit(bias)>merit(best):
            best=bias.copy()
    return best


def unseen_goals(c,physical,latent):
    k=len(c)
    rng=np.random.default_rng(1265)
    record=dict(base=0.,physical=0.,latent=0.,count=0)
    def trials(candidate,goals,metric):
        a,b,g=np.array([(i,j,g) for i,j in combinations(candidate,2) for g in goals]).T
        diff=metric[a,g]-metric[b,g]
        keep=abs(diff)>.01*np.ptp(metric[np.ix_(candidate,goals)])
        return a[keep],b[keep],(c[a,g]-c[b,g])[keep],np.sign(diff[keep])
    for _ in range(12):
        ix=rng.permutation(k)
        candidate=ix[:k//2]
        groups=np.array_split(ix[k//2:],2)
        for train,test in (groups,groups[::-1]):
            a,b,m,s=trials(candidate,test,physical)
            evaluate=lambda bias:np.sum((1+s*np.sign(m+bias[a]-bias[b]))/2)
            record["count"]+=len(a)
            record["base"]+=evaluate(np.zeros(k))
            for name,metric in (("physical",physical),("latent",latent)):
                aa,bb,mm,ss=trials(candidate,train,metric)
                record[name]+=evaluate(shared_bias(k,aa,bb,mm,ss))
    return record


def fit(c,dist,sites,alternate=None):
    k=len(c)
    a,b,g=np.array([(a,b,g) for a,b in combinations(range(k),2) for g in range(k) if g not in (a,b)]).T
    label=dist[a,g]-dist[b,g]
    keep=abs(label)>.01*np.ptp(dist)
    a,b,g,s=a[keep],b[keep],g[keep],np.sign(label[keep])
    margin=c[a,g]-c[b,g]
    def count(bias,mask):
        return np.sum(((1+s*np.sign(margin+bias[a]-bias[b]))/2)[mask])
    upper=0.
    for i,j in combinations(range(k),2):
        mask=(a==i)&(b==j)
        upper+=threshold(margin[mask],s[mask])[1]
    zero=np.zeros(k)
    all_goals=np.ones(s.shape,dtype=bool)
    base=count(zero,all_goals)
    # Construct feasible global offsets. No global optimality claim for the lower bound.
    best=shared_bias(k,a,b,margin,s)
    improved=count(best,all_goals)
    matrix=2*(sites-sites.mean(0))/sites.shape[-1]
    proj=np.linalg.lstsq(matrix,best-best.mean(),rcond=1e-10)[0]
    err=np.max(abs(matrix@proj-(best-best.mean())))
    feasible=err<1e-8
    assert base<=improved<=upper<=len(a)
    realized=c+(matrix@proj)[:,None]
    realized_correct=((1+s*np.sign(realized[a,g]-realized[b,g]))/2).sum()
    result=dict(base=base,lower=improved,upper=upper,count=len(a),
                reconstructed_correct=realized_correct,translation_feasible=bool(feasible),
                offset_reconstruction_residual=float(err),translation_norm=float(np.linalg.norm(proj)))
    if alternate is not None:
        result.update({f"cross_{name}":val for name,val in unseen_goals(c,dist,alternate).items()})
    return result


@torch.no_grad()
def run(task):
    model=None
    out={}
    for stage,bank in (("primary",shared(task)),("independent",native_bank(task))):
        ids,h,pre,opts,y,dist=bank
        if model is None:
            model=model_for(task,opts.shape[-1]//5).eval()
        # The independent menu contains commands paired with their reversed schedules.
        q=grid(model,h,pre,opts,False) if stage=="primary" else rollout(model,h,pre,opts).double()
        cost=(q[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
        latent=(y.double()[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
        stats=[fit(c,d,v,l) for c,d,v,l in zip(cost,dist,q.numpy(),latent)]
        out[stage]={k:[x[k] for x in stats] for k in stats[0]}
        out[stage]["ids"]=list(map(int,ids))
    assert set(out["primary"]["ids"]).isdisjoint(out["independent"]["ids"])
    (HERE/f"goal-independent-offsets-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:] or ("reacher","pusht","cube","tworooms"):
        run(task)
