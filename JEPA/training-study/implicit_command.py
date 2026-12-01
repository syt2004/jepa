"""Fit the command implied by a predicted middle state, then cancel it during rollout."""
import json
import sys

import torch

from episodic_displacement import probe
from log_displacement import views
from lost_partial_goal import terminal
from method_pilot import HERE, model_for, panel
from trace_offset import assemble


def features(h,a):
    parts=[h[:,-1],h[:,-1]-h[:,-2],a.flatten(1)]
    return torch.cat([p/p.shape[-1]**.5 for p in parts],1).double()


@torch.no_grad()
def labels(m, h, a, observed_mid, endpoint, system=False):
    def read(delta):
        raw=a.clone()
        raw[:,-1]+=delta
        return terminal(m,h,m.action_encoder(raw))
    dim=a.shape[-1]//5
    axes=torch.eye(dim).repeat(1,5)*.1
    b=torch.stack([(read(v)-read(-v))/.2 for v in axes],-1)
    q=read(torch.zeros_like(a[:,-1]))
    clean=terminal(m,torch.cat((h[:,:2],observed_mid[:,None]),1),m.action_encoder(a))
    if system:
        return b,clean-q,endpoint-q
    inverse=torch.linalg.pinv(b,rtol=1e-4)
    def solve(target):
        proposal=(inverse@(target-q).unsqueeze(-1)).squeeze(-1)
        return limit(proposal)
    return solve(clean),solve(endpoint),clean


def limit(delta):
    return delta*(.25/delta.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)


def ridge(x,y):
    mean=x.mean(0)
    xc=x-mean
    gram=xc@xc.T
    penalty=.1*gram.diag().mean().clamp_min(1e-12)
    w=xc.T@torch.linalg.solve(gram+penalty*torch.eye(len(x),dtype=x.dtype),y.double()-y.double().mean(0))
    intercept=y.double().mean(0)-mean@w
    return lambda h,a:limit((features(h,a)@w+intercept).float())


def effect_regression(x,b,target,fit,cal):
    # Ridge fit in endpoint units. Compress the design to its exact training row space.
    mean=x[fit].mean(0)
    _,s,v=torch.linalg.svd(x[fit]-mean,full_matrices=False)
    scale=s.square().mean().sqrt().clamp_min(1e-9)
    basis=v.T/scale
    def design(x):
        values=(x-mean)@basis
        return torch.cat((torch.ones_like(values[:,:1]), values),1)
    h=design(x[fit])
    bb=b[fit].double()
    gram=bb.transpose(1,2)@bb
    rhs=(bb.transpose(1,2)@target[fit].double().unsqueeze(-1)).squeeze(-1)
    penalty=.1*gram.diagonal(dim1=1,dim2=2).mean().clamp_min(1e-9)
    def normal(w):
        applied=(gram@(h@w).unsqueeze(-1)).squeeze(-1)
        return h.T@applied+penalty*w
    # Matrix-free conjugate gradients for the positive definite normal equation.
    w=torch.zeros(h.shape[-1],b.shape[-1],dtype=torch.float64)
    r=h.T@rhs
    p=r.clone()
    for _ in range(160):
        ap=normal(p)
        norm=r.square().sum()
        if norm<1e-18:
            break
        alpha=norm/(p*ap).sum().clamp_min(1e-30)
        w=w+alpha*p
        r=r-alpha*ap
        p=r+r.square().sum()/norm*p
    response=lambda x:limit((design(x)@w).float())
    effect=(b[cal]@response(x[cal]).unsqueeze(-1)).squeeze(-1)
    gain=((effect*target[cal]).sum()/effect.square().sum().clamp_min(1e-15)).clamp(0,1)
    return (lambda h,a:gain*response(features(h,a))),gain.item()


@torch.no_grad()
def run(task,metric=False):
    m,x,raw,ids,*_=assemble(task)
    sets,plans=views(task,ids)
    dim=raw.shape[-1]//5
    def apply(h,a,delta):
        c=a.clone()
        c[:,-1]+=delta.repeat(1,5)
        return terminal(m,h,m.action_encoder(c))
    def context(x,a):
        mid=m.predict(x[:,:2],m.action_encoder(a[:,:2]))[:,-1:]
        return torch.cat((x[:,:2],mid),1)
    h=context(x,raw)
    if metric:
        b,target,terminal_target=labels(m,h,raw,x[:,2],x[:,3],True)
    else:
        orig,direct,_=labels(m,h,raw,x[:,2],x[:,3])
    xx=features(h,raw)
    tx,ta,tids=panel(task,HERE/f"fresh-{task}.npz")
    assert set(ids).isdisjoint(tids)
    out={"test":{k:v[0] for k,v in sets.items()},"fresh":tids.tolist(),"seeds":{}}
    for seed in (117,941,2027):
        gen=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(ids),generator=gen)
        picked=order[:80]
        fit=torch.arange(len(x)).reshape(-1,3)[picked].flatten()
        row={"train":ids[picked].tolist(),"arms":{}}
        rules={"native":lambda h,a:torch.zeros(len(h),dim)}
        if metric:
            cal=torch.arange(len(x)).reshape(-1,3)[order[80:]].flatten()
            shuffled=target.clone()
            shuffled[fit]=target[fit].reshape(80,3,-1).roll(1,0).reshape(len(fit),-1)
            # Calibrate every candidate on its intended label on untouched training episodes.
            row["gain"]={}
            for k,t in (("implied",target),("terminal",terminal_target),("shuffled",shuffled)):
                rules[k],row["gain"][k]=effect_regression(xx,b,t,fit,cal)
        else:
            rules.update(implied=ridge(xx[fit],orig[fit]),terminal=ridge(xx[fit],direct[fit]),
                         shuffled=ridge(xx[fit],orig[fit].reshape(80,3,dim).roll(1,0).reshape(-1,dim)))
        for mode,rule in rules.items():
            scores={}
            for tag,(_,pre,prefix,branches,goals,dist) in sets.items():
                n,k=branches.shape[:2]
                a=torch.cat((prefix[:,None].expand(-1,k,-1,-1),branches[:,:,None]),2).flatten(0,1)
                hh=context(pre,prefix).repeat_interleave(k,0)
                p=apply(hh,a,rule(hh,a)).reshape_as(goals)
                scores[tag]=probe(p,goals,dist)
            # Five-step plan. The first two inputs lack a three-frame context for the fitted head.
            s,g,commands,_,ok,physical=plans
            n,k,T,adim=commands.shape
            aa=commands.reshape(-1,T,adim)
            history=s.repeat_interleave(k,0)
            for j in range(T):
                hh=history[:,-3:]
                ca=aa[:,max(0,j-2):j+1]
                delta=rule(hh,ca) if j>=2 else torch.zeros(len(ca),dim)
                history=torch.cat((history,apply(hh,ca,delta)[:,None]),1)
            from motion_train import choose
            cost=(history[:,-1].reshape(n,k,-1)-g).square().mean(-1).numpy()
            scores["plan"]={"distance":choose(cost,physical)[0].tolist(),"success":choose(cost,ok)[0].tolist()}
            drift=[]
            for t in range(3):
                a=ta[:,t:t+3]
                true=tx[:,t:t+3]
                hh=context(true,a)
                delta=rule(hh,a)
                clean=terminal(m,true,m.action_encoder(a))
                drift.append((apply(hh,a,delta)-clean).square().mean(-1))
            scores["drift"]=torch.stack(drift).mean(0).tolist()
            row["arms"][mode]=scores
        out["seeds"][str(seed)]=row
    stem="implicit-effect" if metric else "implicit-command"
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in (x for x in sys.argv[1:] if not x.startswith("--")):
        run(task,"--metric" in sys.argv)
