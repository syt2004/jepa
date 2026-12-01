"""Can the action evidence in ordinary transitions define a useful training geometry?"""
import json
import sys

import numpy as np
import torch

from action_moment import collect
from action_plane_summary import summarize
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from trace_offset import test_sets
from witness_switch import pair_metrics


def rollout(model,h,prev,actions):
    n,k,_=actions.shape
    mid=model.predict(h[:,:2],model.action_encoder(prev))[:,-1:]
    hist=torch.cat((h[:,:2],mid),1).repeat_interleave(k,0)
    raw=torch.cat((prev.repeat_interleave(k,0),actions.flatten(0,1)[:,None]),1)
    return model.pred_proj.net[-1](collect(model,hist,model.action_encoder(raw)).float()).reshape(n,k,-1)


def covariance(x):
    x=x.reshape(-1,x.shape[-1]).double()
    x=x-x.mean(0)
    return x.T @ x / len(x)


def metrics(model,z,u,seed):
    generator=torch.Generator().manual_seed(seed)
    b=len(z)
    prev=u[:,:2]
    # Within each history the empirical action menu is the factual command and five independent log commands.
    shifts=[0]+(torch.randperm(b-1,generator=generator)[:5]+1).tolist()
    options=torch.stack([u[:,2].roll(s,0) for s in shifts],1)
    mu=rollout(model,z,prev,options).double()
    e=z[:,3].double()-mu[:,0]
    signal=covariance(mu-mu.mean(1,keepdim=True))
    noise=covariance(e)
    d=e.shape[-1]
    eye=torch.eye(d,dtype=torch.double)
    # Trace-scaled ridge is fixed before physical outcomes are read.
    def precision(c):
        return torch.linalg.inv(c+c.trace()/d*eye)
    inv=precision(noise)
    def bounded(m):
        return .5*(eye + m*(d/m.trace().clamp_min(1e-18)))
    rot=torch.linalg.qr(torch.randn((d,d),generator=generator,dtype=torch.double)).Q
    motion=covariance(z[:,3]-z[:,2])
    all_states=covariance(z)
    out={"native":eye,"odds":bounded(inv @ signal @ inv),
         "signal":bounded(signal),"precision":bounded(inv),
         "movement":bounded(inv @ motion @ inv),"state_precision":bounded(precision(all_states)),
         "rotated":bounded(inv @ rot @ signal @ rot.T @ inv)}
    return out


def cost(x,y,metric):
    delta=x[:,:,None].double()-y[:,None].double()
    return ((delta@metric)*delta).mean(-1).numpy()


def categories(native,observed,physical):
    from itertools import combinations
    k=native.shape[1]
    i,j,g,h=np.array([(i,j,g,h) for i,j in combinations(range(k),2)
                      for g,h in combinations([a for a in range(k) if a not in (i,j)],2)]).T
    def gap(d):
        return np.stack((d[:,j,g]-d[:,i,g],d[:,j,h]-d[:,i,h]),-1)
    truth=gap(physical)
    allowed=(truth.prod(-1)<0)&(np.abs(truth).min(-1)>.01)
    counts={}
    codes=[]
    for d in (native,observed):
        s=gap(d)*truth
        codes.append(np.where((s==0).any(-1),2,(s>0).all(-1).astype(int)))
    for i,a in enumerate(("wrong","right","tie")):
        for j,b in enumerate(("wrong","right","tie")):
            counts[a+"_"+b]=int(((codes[0]==i)&(codes[1]==j)&allowed).sum())
    return counts


def run(task,form_factory=metrics,stem="goal-log-odds",main="odds"):
    chunks=[panel(task,ROOT/tag/task/"observations.npz") for tag in ("prospective","timing","replication")]
    z,u=[torch.cat([chunk[i] for chunk in chunks]) for i in (0,1)]
    ids=np.concatenate([chunk[2] for chunk in chunks])
    model=model_for(task,u.shape[-1]//5).requires_grad_(False).eval()
    tests=test_sets(task,set(ids))
    head=model.pred_proj.net[-1]
    initial=head.weight.clone()
    scores={tag:{} for tag in tests}
    evidence={}
    out={"train":ids.tolist(),"splits":{},"held":{tag:v[0] for tag,v in tests.items()}}
    for seed in SEEDS:
        order=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        bank,fit=order[:56],order[56:]
        out["splits"][str(seed)]={"calibration":ids[bank].tolist(),"learner":ids[fit].tolist()}
        with torch.no_grad():
            forms=form_factory(model,z[bank],u[bank],seed)
        head.weight.requires_grad_(True)
        cmd=model.action_encoder(u[fit,:3])
        mid=model.predict(z[fit,:2],cmd[:,:2])[:,-1]
        q=model.predict(torch.cat((z[fit,:2],mid[:,None]),1),cmd)[:,-1]
        e=torch.stack((mid-z[fit,2],q-z[fit,3]),1).double()
        grads={}
        for mode,m in forms.items():
            grads[mode],=torch.autograd.grad(((e@m)*e).mean(),head.weight,retain_graph=True)
        head.weight.requires_grad_(False)
        for tag,(_,h,prev,act,y,phys) in tests.items():
            with torch.no_grad():
                native=rollout(model,h,prev,act)
                if tag not in evidence:
                    evidence[tag]=categories(cost(native,y,forms["native"]),cost(y,y,forms["native"]),phys)
                def save(label,c):
                    scores[tag].setdefault(label,[]).append(pair_metrics(c,phys))
                for mode,m in forms.items():
                    save("real_"+mode,cost(y,y,m))
                    save("base_"+mode,cost(native,y,m))
                    head.weight.copy_(initial-.003*initial.norm()*grads[mode]/grads[mode].norm())
                    pred=rollout(model,h,prev,act)
                    save("train_"+mode,cost(pred,y,forms["native"]))
                    save("joint_"+mode,cost(pred,y,m))
                    if mode=="native":
                        save("ordinary_"+main,cost(pred,y,forms[main]))
                    head.weight.copy_(initial)
    out["actual_endpoints"]=evidence
    out["results"]={}
    for tag,rows in scores.items():
        out["results"][tag]={}
        for name in ("real_"+main,"base_"+main,"train_"+main,"joint_"+main,"real_native"):
            refs=[nm for nm in rows if nm.startswith(name.split("_")[0]+"_")]
            if name=="real_native": refs=["base_native"]
            if name=="joint_"+main: refs+=["ordinary_"+main]
            out["results"][tag][name]={ref:summarize({name:rows[name],ref:rows[ref]},ref)[name] for ref in refs if ref!=name}
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,evidence["natural"],out["results"]["natural"]["real_native"],
          out["results"]["natural"]["joint_"+main]["joint_native"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
