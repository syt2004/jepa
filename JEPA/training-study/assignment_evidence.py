"""A controlled assignment-law check on real branches and a separate fit from ordinary logs."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_interaction import shared
from action_moment import collect
from assignment_credit import fit_law,odds,residual_reference
from balanced_response import alternative
from forecast_rotation import training_data
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from native_twelve_geometry import native_bank
from spatial_current import scoring


def true_branches(model,bank):
    ids,h,pre,a,y,d=bank
    mid=model.predict(h[:,:2],model.action_encoder(pre))[:,-1:]
    h=torch.cat((h[:,:2],mid),1)
    f=alternative(model,h,pre,a)
    y=y.double()
    r=y-model.pred_proj.net[-1](f.float()).double()
    return ids,pre,a,f,r,y,d


def gram(res1,res2,feat1,feat2):
    # The Frobenius inner product of two averages of two outer products.
    return sum((res1[:,j]@res2[:,k].T)*(feat1[:,j]@feat2[:,k].T)
               for j in range(2) for k in range(2))/4


def design(data,law,generator):
    ids,pre,actions,f,r,_,_=data
    count,k=f.shape[:2]
    pair=torch.randperm(count,generator=generator)[:count-count%2].reshape(-1,2)
    i,j=pair.T
    a,b=torch.rand(len(pair),k,generator=generator).argsort(1)[:,:2].T
    fa=f[i,a]-f[i,b]
    fb=f[j,b]-f[j,a]
    cols=torch.stack((fa,fb),1)
    left=torch.stack((r[i,a],r[j,b]),1)
    right=-torch.stack((r[i,b],r[j,a]),1)
    g11=gram(left,left,cols,cols)
    g22=gram(right,right,cols,cols)
    g12=gram(left,right,cols,cols)
    G=torch.cat((torch.cat((g11,g12),1),torch.cat((g12.T,g22),1)))
    # An externally specified *simulated assignment* on physically measured potential outcomes.
    # Magnitude 0.8 is fixed to create a finite-overlap test; no log outcome is used.
    guess=((pre[i,-1]-pre[j,-1]).double()@law*(actions[i,a]-actions[i,b]).double()).sum(1)
    raw=((pre[i,-1]-pre[j,-1]).double()*(actions[i,a]-actions[i,b]).double()).sum(1)
    p=torch.where(raw>=0,.8,.2).double()
    phat=torch.sigmoid(guess)
    target=torch.cat((p*(1-p),p*(1-p)))
    denom=(target@G@target).clamp_min(1e-20)
    out={}
    for mode,(one,other) in dict(exact=(1-p,p),estimated=(1-phat,phat),uniform=(p*0+.5,p*0+.5),
                                equal_mass=(p*0+2*.8*.2,p*0+2*.8*.2)).items():
        weights=torch.cat((p*one,(1-p)*other))
        diff=weights-target
        bias=diff@G@diff
        variance=(p*(1-p)*(one.square()*g11.diag()+other.square()*g22.diag()
                             -2*one*other*g12.diag())).sum()
        out[mode]=dict(bias=float(bias/denom),variance=float(variance/denom))
    assert abs(out['exact']['bias'])<1e-14
    return out


def audit_law(z,raw,law,fit,eval_ids,generator):
    # Train a richer, independent auditor on different episodes; labels only indicate original assignment.
    # Conditional mean fit uses a state+previous-action RBF kernel, with a marginal Gaussian noise model.
    def design_matrix(idx):
        ctx=z[idx,1:-1].double().flatten(0,1)
        prev=raw[idx,:-1].double().flatten(0,1)
        y=raw[idx,1:].double().flatten(0,1)
        return ctx,prev,y
    h,x,y=design_matrix(fit)
    vh,vx,vy=design_matrix(eval_ids)
    hs=torch.pdist(h).square().median().clamp_min(1e-12)
    xs=torch.pdist(x).square().median().clamp_min(1e-12)
    kernel=lambda a,b:torch.exp(-torch.cdist(a,h).square()/hs-torch.cdist(b,x).square()/xs)
    k=kernel(h,x)
    coef=torch.linalg.solve(k+.2*torch.eye(len(k),dtype=k.dtype),y-y.mean(0))
    err=y-y.mean(0)-k@coef
    cov=err.T@err/len(err)
    cov=.9*cov+.1*cov.diag().mean().clamp_min(1e-12)*torch.eye(cov.shape[0],dtype=cov.dtype)
    pred=torch.linalg.solve(cov,(kernel(vh,vx)@coef).T).T
    n=len(eval_ids)
    actual,advanced,weighted=[],[],[]
    # Independent-episode pairs, same position in each clip.
    for turn in range(4):
        idx=torch.randperm(n,generator=generator)
        left,right=idx[:n//2]*4+turn,idx[n//2:2*(n//2)]*4+turn
        gap=vy[left]-vy[right]
        score=((vx[left]-vx[right])@law*gap).sum(-1)
        companion=((pred[left]-pred[right])*gap).sum(-1)
        actual.append(score)
        advanced.append(companion)
        weighted.append(torch.sigmoid(-score))
    score,adv,w=map(torch.cat,(actual,advanced,weighted))
    acc=lambda logits:((logits.sign()+1)/2)
    return dict(episodes=len(eval_ids),pairs=len(w),nll=F.softplus(-score).mean().item(),
                nll_auditor=F.softplus(-adv).mean().item(),accept=w.mean().item(),
                ess=(w.sum().square()/w.square().sum()).item(),auditor_accuracy=acc(adv).mean().item(),
                weighted_auditor_accuracy=(w*acc(adv)).sum().item()/w.sum().item())


@torch.no_grad()
def run(task):
    banks={'eight':shared(task),'twelve':native_bank(task)}
    excluded=set().union(*(set(b[0]) for b in banks.values()))
    ids,z,u=training_data(task,excluded)
    generator=torch.Generator().manual_seed(31849)
    idx=torch.randperm(len(ids),generator=generator)
    half=len(idx)//2
    groups=[idx[:half],idx[half:]]
    out=dict(train=ids.tolist(),law=[])
    laws=[fit_law(u[part]) for part in groups]
    for a,b in ((0,1),(1,0)):
        out['law'].append(audit_law(z,u,laws[a],groups[a],groups[b],generator))
    m=model_for(task,u.shape[-1]//5).eval()
    head=m.pred_proj.net[-1]
    orig=head.weight.clone()
    info={k:true_branches(m,b) for k,b in banks.items()}
    out['controlled']={k:[design(v,fit_law(u),generator) for _ in range(32)] for k,v in info.items()}
    # Each episode is seen in one side of cross-fitting. Pair only inside the held fold.
    estimates={}
    feats=[]
    residuals=[]
    for gi,part in enumerate(groups):
        n=(len(part)//2)*2
        chosen=part[:n]
        pairs=torch.arange(n)^1
        law=laws[1-gi]
        for t in range(3):
            h=z[chosen,t:t+2]
            a=u[chosen,t:t+3]
            mid=m.predict(h,m.action_encoder(a[:,:2]))[:,-1:]
            phi=alternative(m,torch.cat((h,mid),1),a[:,:2],torch.stack((a[:,2],a[pairs,2]),1))
            r=z[chosen,t+3].double()-head(phi[:,0].float()).double()
            direction=phi[:,0]-phi[:,1]
            weight=torch.sigmoid(-odds(law,a[:,1],a[:,2],pairs))
            feats.append(phi[:,0])
            residuals.append(r)
            baseline=residual_reference(h[:,-1],a[:,1],a[:,2],pairs,r.float()).double()
            margin=residual_reference(h[:,-1],a[:,1],a[:,2],pairs,r.float(),local=False).double()
            for mode,g in dict(native=r.T@phi[:,0],balanced=(r*weight[:,None]).T@direction,
                     uniform=(r*.5).T@direction,wrong=(r*weight.roll(2)[:,None]).T@direction,
                     orthogonal=((r-baseline)*weight[:,None]).T@direction,
                     marginal=((r-margin)*weight[:,None]).T@direction).items():
                estimates[mode]=estimates.get(mode,0)+g
    features,residuals=map(torch.cat,(feats,residuals))
    out['heads']={}
    for mode,d in estimates.items():
        rms=(features@d.T).square().mean().sqrt().clamp_min(1e-20)
        move=.1*residuals.square().mean().sqrt()*d/rms
        head.weight.copy_(orig+move.float())
        row={}
        for tag,(held,h,pre,act,y,metric) in banks.items():
            f,r=info[tag][3:5]
            actual=r-r.mean(1,keepdim=True)
            change=(f-f.mean(1,keepdim=True))@move.T
            alltrue=actual.flatten(0,1).T@(f-f.mean(1,keepdim=True)).flatten(0,1)
            cos=float((alltrue*d).sum()/(alltrue.norm()*d.norm()).clamp_min(1e-16))
            q=rollout(m,h,pre,act).double()
            y=y.double()
            err=y-q
            c=(q[:,:,None]-y[:,None]).square().mean(-1)
            row[tag]=dict(ids=held,cos=cos,native=actual.square().sum((1,2)).tolist(),
                          predicted=(actual-change).square().sum((1,2)).tolist(),
                          real=(err-err.mean(1,keepdim=True)).square().sum((1,2)).tolist(),
                          scores=scoring(c.numpy(),metric))
        out['heads'][mode]=row
    head.weight.copy_(orig)
    (HERE/f'assignment-evidence-{task}.json').write_text(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(sys.argv[1])
