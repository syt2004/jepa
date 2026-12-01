"""Can a resolved error forecast a frozen open-loop error with zero additional observations?"""
from innovation_audit import HERE, ROOT, TASKS, fit, model_for
from task_units import FIELD,native,encode_state
import json
import numpy as np
import torch


def transform(task,state):
    shape=state.shape
    val=encode_state(task,native(task,state.reshape(-1,shape[-1])))
    return val.reshape(*shape[:-1],-1)


def readout(task,exclude):
    group=lambda ep: int(ep)//101 if task=="pusht" else int(ep)
    seen=set(exclude)
    xx,yy=[],[]
    paths=[ROOT/task/"observations.npz",ROOT/"prospective"/task/"observations.npz"]
    paths.extend(ROOT/d/task/f for d,f in (("equal-source","test.npz"),("mean-edit","test.npz"),
                 ("factual-support","observations.npz"),("support-holdout","test.npz"),("probability","test.npz")))
    for path in paths:
        with np.load(path) as p:
            n=len(p["eps"])
            states=p[FIELD[task]][:2*n].reshape(n,2,-1)
            for j,ep in enumerate(p["eps"]):
                if group(ep) in seen:
                    continue
                seen.add(group(ep))
                xx.extend((p["start"][j],p["goal"][j]))
                yy.extend(states[j])
    x=np.array(xx,dtype=float)
    y=transform(task,np.array(yy)).astype(float)
    scale=np.maximum(y.std(0),1e-6)
    y=y/scale
    x0,y0=x.mean(0),y.mean(0)
    xc=x-x0
    gram=xc.T@xc
    w=np.linalg.solve(gram+.05*np.trace(gram)/len(gram)*np.eye(len(gram)),xc.T@(y-y0))
    return w,y0-x0@w,scale,len(x)//2


@torch.inference_mode()
def extract(task,split,m):
    with np.load(ROOT/split/task/"observations.npz") as p:
        z=torch.from_numpy(p["anchors"])
        n=len(z)
        u=torch.tensor((p["actions"]-p["mean"])/p["sd"],dtype=torch.float32).reshape(n,5,-1)
        state=p[FIELD[task]][:2*n].reshape(n,2,-1)[:,1]
        eps=p["eps"]
    a=m.action_encoder(u)
    path=z[:,:3]
    previous=(z[:,2]-m.predict(z[:,:2],a[:,:2])[:,-1]).double().numpy()
    preds=[]
    for step in range(2,5):
        next_z=m.predict(path[:,-3:],a[:,step-2:step+1])[:,-1:]
        preds.append(next_z)
        path=torch.cat((path,next_z),dim=1)
    pred=torch.cat(preds,dim=1).double().numpy()
    return dict(r=previous,delta=(z[:,2]-z[:,1]).double().numpy(),state=z[:,2].double().numpy(),
                e=z[:,3:].double().numpy()-pred,p=pred,y=transform(task,state),ids=eps)


def forecast_error(train,test,keys,horizon):
    def xs(p):
        return np.stack([p[k] for k in keys],axis=-1)[:,None]
    coef,x0,y0=fit(xs(train),train["e"][:,horizon:horizon+1])
    return ((xs(test)-x0)@coef+y0)[:,0]


def audit(task):
    with np.load(ROOT/"timing"/task/"observations.npz") as p:
        m=model_for(task,len(p["sd"]))
    train,test1,test2=[extract(task,s,m) for s in ("prospective","timing","replication")]
    test={k:np.concatenate([test1[k],test2[k]]) for k in train}
    ids=test["ids"]//101 if task=="pusht" else test["ids"]
    w,b,scale,n=readout(task,set(ids))
    wy=test["y"]/scale
    def mse(x):
        return np.mean(x**2,axis=-1)
    rng=np.random.default_rng(92318)
    boot=np.hstack([np.vstack([np.ones(m),rng.multinomial(m,np.full(m,1/m),4000)]) for m in (len(test1["r"]),len(test2["r"]))])
    def delta(base,more):
        x=1-(boot@more)/(boot@base)
        return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    report={}
    for h in range(3):
        c=forecast_error(train,test,["state","delta"],h)
        r=forecast_error(train,test,["state","delta","r"],h)
        e=test["e"][:,h]
        raw=mse(e)
        report[str(h+1)]={"increment":delta(mse(e-c),mse(e-r)),"native_mse":raw.mean()}
        if h==2:
            phys=test["p"][:,h]@w+b
            goal_target=(test["p"][:,h]+e)@w+b
            report["physical"]={"increment":delta(mse(phys+c@w-wy),mse(phys+r@w-wy)),
                    "real_frame_readout_r2":float(1-mse(goal_target-wy).sum()/mse(wy-wy.mean(0)).sum()),
                    "readout_groups":n}
    (HERE/f"horizon-{task}.json").write_text(json.dumps(report,indent=2))
    print(task,report,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in TASKS:
        audit(t)
