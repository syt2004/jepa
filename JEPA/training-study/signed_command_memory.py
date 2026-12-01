"""Does the action-equivalent error of a just-observed transition predict the next one?"""
import json
import sys

import numpy as np
import torch

from action_units import chart, weights
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from protected_response import physical, predict
from witness_switch import pair_metrics


def bounded(v):
    return v*(.5/v.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-10)).clamp(max=1.)


@torch.no_grad()
def observe(m,h,u,following,truth,end):
    current=predict(m,h,u)
    def advance(mid):
        return predict(m,torch.cat((h[:,1:],mid[:,None]),1),following)
    future=advance(current)
    # Compute two changes induced by a virtual correction to the current command.
    now,later=[],[]
    for j in range(u.shape[-1]):
        dv=torch.zeros_like(u)
        dv[:,-1,j]=.125
        hi,lo=predict(m,h,u+dv),predict(m,h,u-dv)
        now.append((hi-lo)/.25)
        later.append((advance(hi)-advance(lo))/.25)
    B,C=(torch.stack(values,1).double() for values in (now,later))
    left,sv,axis=torch.linalg.svd(B,full_matrices=False)
    def inverse(left,sv,axis,err):
        inv,_=weights(sv)
        return (left@(((axis@err.unsqueeze(-1)).squeeze(-1)*inv).unsqueeze(-1))).squeeze(-1)
    target=bounded(inverse(left,sv,axis,truth.double()-current.double()))
    previous=predict(m,h[:,:2],u[:,:2])
    old=chart(m,h[:,:2],u[:,:2])
    measured=bounded(inverse(*old,h[:,2]-previous))
    def apply(delta):
        act=u.clone()
        act[:,-1]+=bounded(delta).to(act.dtype)
        p=predict(m,h,act)
        return p,advance(p)
    return dict(B=B,C=C,mid=(truth-current).double(),end=(end-future).double(),
                action=u[:,-1].double(),past=u[:,-2].double(),previous=measured.double(),
                target=target,raw=current,future=future,apply=apply)


def regress(features,data,idx,units):
    X=features[idx]
    if units:
        gram=X.T@X
        reg=.03*gram.diag().mean()
        return torch.linalg.solve(gram+reg*torch.eye(len(gram)),X.T@data['target'][idx])
    # Exact least squares for the local first-order ordinary two-step objective.
    B,C=(data[k][idx] for k in ('B','C'))
    metric=B@B.mT+C@C.mT
    rhs=(B@data['mid'][idx,:,None]+C@data['end'][idx,:,None]).squeeze(-1)
    gram=torch.einsum('nf,ng,nij->figj',X,X,metric).reshape(X.shape[1]*B.shape[1],-1)
    reg=.03*gram.diag().mean()
    return torch.linalg.solve(gram+reg*torch.eye(len(gram)),(X.T@rhs).flatten()).reshape(X.shape[1],-1)


def visual_design(X,T,x,h,fit):
    # Measure distances in observable histories. The two views receive equal
    # block weights; the scale and all landmark locations use fit episodes only.
    z=x[:,2].double()
    motion=(x[:,2]-x[:,1]).double()
    q=h[:,2].double()
    v=(h[:,2]-h[:,1]).double()
    blocks=[]
    for source,test in ((X,T),(z,q),(motion,v)):
        ref=source[fit]
        scale=(ref-ref.mean(0)).square().sum(1).mean().sqrt().clamp_min(1e-8)
        blocks.append(((source-ref.mean(0))/scale,(test-ref.mean(0))/scale))
    S,Q=[torch.cat([b[j] for b in blocks],1) for j in (0,1)]
    # One landmark per distinct training log, up to 48 logs.
    centers=S[fit[::2][:48]]
    band=torch.pdist(centers).median().square().clamp_min(1e-8)
    def phi(source):
        K=torch.exp(-torch.cdist(source,centers).square()/band)
        return torch.cat((torch.ones(len(K),1),K),1)
    return phi(S),phi(Q)


def run(task,visual=False):
    parts=[panel(task,ROOT/name/task/'observations.npz') for name in ('prospective','timing','replication')]
    z,u=(torch.cat([p[j] for p in parts]) for j in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    x=z.unfold(1,5,1).transpose(2,3).flatten(0,1)
    a=u.unfold(1,4,1).transpose(2,3).flatten(0,1)
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    train=observe(m,x[:,:3],a[:,:3],a[:,1:],x[:,3],x[:,4])
    groups,h,prefix,branch,s,next_a,end,dist=physical(task,set(ids))
    n,k,d=s.shape
    seq=torch.cat((prefix.repeat_interleave(k,0),branch.reshape(n*k,1,-1)),1)
    following=torch.cat((seq[:,1:],next_a.repeat_interleave(k,0)),1)
    test=observe(m,h.repeat_interleave(k,0),seq,following,s.flatten(0,1),end.flatten(0,1))
    def evaluate(shift):
        p,y=test['apply'](shift)
        cost=(y.reshape(n,k,1,d).double()-end[:,None].double()).square().mean(-1)
        stats=pair_metrics(cost.numpy(),dist)
        stats['middle']=(p-s.flatten(0,1)).square().reshape(n,k,d).mean((1,2)).tolist()
        stats['end']=(y-end.flatten(0,1)).square().reshape(n,k,d).mean((1,2)).tolist()
        # Only the identifiable control coordinates should count. Measure their realized effect in z.
        amount=(test['B'].mT@bounded(shift).unsqueeze(-1)).squeeze(-1)
        wanted=(test['B'].mT@test['target'].unsqueeze(-1)).squeeze(-1)
        stats['amplitude_error']=(amount-wanted).square().reshape(n,k,d).mean((1,2)).tolist()
        return stats
    zero=torch.zeros_like(test['target'])
    out=dict(train=ids.tolist(),test=groups,base=evaluate(zero),oracle=evaluate(test['target']),seeds={})
    def inputs(data,mode,fit=None):
        raw=[data['action'],data['past']]
        prev=data['previous']
        if mode=='wrong':
            size=2 if fit is not None else k
            prev=prev.reshape(-1,size,prev.shape[-1]).roll(1,0).flatten(0,1)
        if mode!='blind':
            raw.append(prev.abs() if mode=='absolute' else prev)
        return torch.cat(raw,1)
    for seed in SEEDS:
        ix=np.random.default_rng(seed).permutation(len(ids))
        fit,cal=[(2*v[:,None]+np.arange(2)).flatten() for v in (ix[:80],ix[80:])]
        row={}
        for mode,obj in [('signed','units'),('wrong','units'),('absolute','units'),('blind','units'),('signed','two')]:
            X,T=inputs(train,mode,fit),inputs(test,mode)
            if mode=='wrong':
                # Permute within each partition, never borrow a calibration label for fitting.
                for ixs in (fit,cal):
                    v=train['previous'][ixs]
                    X[ixs,-v.shape[-1]:]=v.reshape(-1,2,v.shape[-1]).roll(1,0).flatten(0,1)
            mu=X[fit].mean(0)
            sd=X[fit].std(0).clamp_min(.05)
            def standardize(A):
                return torch.cat((torch.ones(len(A),1),(A-mu)/sd),1)
            X,T=standardize(X),standardize(T)
            if visual:
                X,T=visual_design(X,T,x,h.repeat_interleave(k,0),fit)
            W=regress(X,train,fit,obj=='units')
            v=bounded(X@W)
            # Choose one common gain using ordinary prediction on withheld factual clips.
            grid=[]
            for gain in (0.,.25,.5,1.):
                p,y=train['apply'](gain*v)
                score=((p[cal]-x[cal,3]).square()+(y[cal]-x[cal,4]).square()).mean()
                grid.append((float(score),gain))
            chosen=min(grid)[1]
            fixed=bounded(T@W)
            row[mode+'_'+obj]=dict(scale=chosen,full=evaluate(fixed),selected=evaluate(chosen*fixed))
            if mode=='signed' and obj=='units' and not visual:
                # Break correspondence at test time only. Keep exactly the same learned map.
                switched=T.clone()
                dim=test['previous'].shape[-1]
                switched[:,-dim:]=T[:,-dim:].reshape(n,k,dim).roll(1,0).flatten(0,1)
                row['swap_test']=evaluate(chosen*bounded(switched@W))
        out['seeds'][str(seed)]=row
    prefix='signed-command-visual' if visual else 'signed-command'
    (HERE/f'{prefix}-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'signed',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1],'--visual' in sys.argv[2:])
