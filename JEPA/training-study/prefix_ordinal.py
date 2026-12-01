"""Can one factual endpoint identify the candidate's score offset against its observed origin?"""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from action_offset_external import rows
from action_moment import collect
from method_pilot import HERE,ROOT,model_for
from native_twelve_geometry import native_bank
from task_units import FIELD,error_units,native


def pooled(px):
    x=px.reshape(-1,*px.shape[-3:]).permute(0,3,1,2).float()/255
    q=F.avg_pool2d(x,4).flatten(1)
    return q.reshape(*px.shape[:-3],-1)


def delta_cost(q,o,g):
    return ((q-o)*(q+o)).mean(-1,keepdim=True)-2*(q-o)@g.T/q.shape[-1]


def hinge(m,s):
    """Minimum-norm minimizer of squared ordinal violations on one scalar per item."""
    t=-m
    def deriv(b):
        return torch.where(s*(b-t)<0,b-t,0.).sum(1,keepdim=True)
    zero=t[:,:1]*0.
    first=deriv(zero)
    lo=t.amin(1,keepdim=True).minimum(zero)
    hi=t.amax(1,keepdim=True).maximum(zero)
    for _ in range(45):
        mid=(lo+hi)/2
        d=deriv(mid)
        incr=(d<0)|((d==0)&(first>0))
        lo,hi=torch.where(incr,mid,lo),torch.where(incr,hi,mid)
    return torch.where(first==0,zero,(lo+hi)/2)[:,0]


def labels(task,p,o,y,goals,pxo,pxy,pxg,so,sy,sg):
    p,o,y,goals=(v.double() for v in (p,o,y,goals))
    u=p-o
    d=y-o
    lower=-u.square().mean(-1)
    upper=d.square().mean(-1)-(p-y).square().mean(-1)
    mid=(lower+upper)/2
    torch.testing.assert_close(mid,(u*(y-p)).mean(-1))
    torch.testing.assert_close((upper-lower)/2,(u*d).mean(-1))
    margin=delta_cost(p,o,goals)
    truth=delta_cost(y,o,goals)
    sign_px=delta_cost(pxy.double(),pxo.double(),pxg.double()).sign()
    sign_state=torch.as_tensor(np.sign(error_units(task,sy[:,None],sg[None],local=True)-
                                       error_units(task,so[:,None],sg[None],local=True)))
    ts={"midpoint":mid,"radial":d.square().mean(-1)-u.square().mean(-1),
        "latent_mean":(truth-margin).mean(1),"latent_votes":hinge(margin,truth.sign()),
        "pixel_votes":hinge(margin,sign_px),"state_votes":hinge(margin,sign_state)}
    return ts,dict(dot=(u*d).mean(-1),length=u.norm(dim=-1)*d.norm(dim=-1))


def predict(model,h,pre,options):
    n,k=options.shape[:2]
    mid=model.predict(h[:,:2],model.action_encoder(pre))[:,-1:]
    ctx=torch.cat((h[:,:2],mid),1).repeat_interleave(k,0)
    acts=torch.cat((pre.repeat_interleave(k,0),options.flatten(0,1)[:,None]),1)
    f=collect(model,ctx,model.action_encoder(acts))
    p=model.pred_proj.net[-1](f.float()).double()
    return p.reshape(n,k,-1),f.reshape(n,k,-1)


def score(c,d,local):
    a,b,m,s=rows(c,d,local)
    pred=(1+s*np.sign(m))/2
    return np.array([pred.sum(),len(s)])


def fit(f,targets,test):
    # 64 training episodes, 16 separate validation episodes, three windows per episode.
    x=f[:64].flatten(0,1)
    mu=x.mean(0)
    x=x-mu
    gram=x@x.T
    s,v=torch.linalg.eigh(gram)
    s=s.clamp_min(0)
    val=(f[64:80].flatten(0,1)-mu)@x.T@v
    eval_data=(test-mu)@x.T@v
    values={}
    regs={}
    for mode,t in targets.items():
        if mode=="state_votes":
            continue
        t=t.reshape(80,3)
        target=t[:64].flatten()
        mean=target.mean()
        rhs=v.T@(target-mean)
        truth=t[64:80].flatten()
        best=(float((truth-mean).square().mean()),None,torch.zeros_like(test[...,0])+mean)
        for r in (.001,.01,.1,1.,10.):
            coef=rhs/(s+r*gram.diag().mean().clamp_min(1e-12))
            err=float((val@coef+mean-truth).square().mean())
            if err<best[0]:
                best=(err,r,eval_data@coef+mean)
        values[mode]=best[2]
        regs[mode]=best[1]
    return values,regs


@torch.no_grad()
def run(task):
    ids,h,pre,opts,y,truth=native_bank(task)
    model=model_for(task,opts.shape[-1]//5).eval()
    with np.load(HERE/f"ordinal-input-{task}.tmp.npz") as f:
        z,u,px=(torch.from_numpy(f[k]) for k in ("z","u","pixels"))
        state,train=f["state"],f["ids"]
    assert len(set(train))==96 and set(ids).isdisjoint(train)
    xp=pooled(px)
    goals=z[80:].flatten(0,1)
    pxg=xp[80:].flatten(0,1)
    sg=state[80:].reshape(-1,state.shape[-1])
    out,features={},[]
    for start in range(3):
        h0=z[:80,start:start+2]
        p,f=predict(model,h0,u[:80,start:start+2],u[:80,start+2:start+3])
        ts,_=labels(task,p[:,0],h0[:,0],z[:80,start+3],goals,xp[:80,start],xp[:80,start+3],pxg,
                    state[:80,start],state[:80,start+3],sg)
        for name,t in ts.items():
            out.setdefault(name,[]).append(t)
        features.append(f[:,0])
    out={k:torch.stack(v,1).flatten() for k,v in out.items()}
    p,f=predict(model,h,pre,opts)
    learned,ridges=fit(torch.stack(features,1),out,f)
    n,k=y.shape[:2]
    with np.load(HERE/f"native-twelve-{task}.npz") as bank:
        state=bank["state"]
    with np.load(HERE/f"tick-pixels-{task}.npz") as bank:
        np.testing.assert_array_equal(bank["ids"],ids)
        pxo=pooled(torch.from_numpy(bank["h"][:,0]))
        pxy=pooled(torch.from_numpy(bank["goal"]))
    with np.load(ROOT/task/"observations.npz") as src:
        groups=src["eps"]//101 if task=="pusht" else src["eps"]
        ix=[np.flatnonzero(groups==i).item() for i in ids]
        so=native(task,src[FIELD[task]][2*np.asarray(ix)])
    origin=h[:,0].repeat_interleave(k,0)
    oracle,geo=labels(task,p.flatten(0,1),origin,y.flatten(0,1),goals,pxo.repeat_interleave(k,0),
                      pxy.flatten(0,1),pxg,np.repeat(so,k,axis=0),state.reshape(n*k,-1),sg)
    all_bias={"native":torch.zeros_like(y[:,:,0])}
    all_bias.update({f"factual_{name}":v.reshape(n,k) for name,v in oracle.items()})
    all_bias.update({f"trained_{name}":v for name,v in learned.items()})
    base=oracle["midpoint"].reshape(n,k)
    all_bias["wrong_action"]=base.roll(1,1)
    rec={}
    for i in range(n):
        keep=np.arange(n)!=i
        c=(p[i,:,None]-y[i,None]).square().mean(-1).numpy()
        cx=(p[i,:,None]-y[keep].flatten(0,1)[None]).square().mean(-1).numpy()
        dx=error_units(task,state[i,:,None],state[keep].reshape(-1,state.shape[-1])[None],local=True)
        for name,v in all_bias.items():
            bias=v[i,:,None].numpy()
            rec.setdefault(name,[]).append([*score(c+bias,truth[i],True),*score(cx+bias,dx,False)])
    result=dict(ids=ids,train=train.tolist(),ridge=ridges,records=rec,
                positive_dot=(geo["dot"].reshape(n,k)>0).double().mean(1).tolist(),
                zero_feasible=((p-y).square().mean(-1)<=(h[:,:1]-y).square().mean(-1)).double().mean(1).tolist())
    (HERE/f"prefix-ordinal-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
