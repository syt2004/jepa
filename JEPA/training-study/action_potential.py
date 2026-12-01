"""Learn state coordinates whose differences account for accumulated logged control."""
import json
import sys

import numpy as np
import torch

from episodic_displacement import probe
from log_displacement import views
from method_pilot import HERE,ROOT,model_for,panel
from motion_train import choose


def integral(u,offset):
    return u.double().unflatten(-1,(5,-1)).mean(-2)+offset


def intervals(z,a):
    # Every episode receives equal weight; each of the 15 non-empty intervals is used once.
    x=[]
    y=[]
    for i in range(a.shape[1]):
        for j in range(i+1,a.shape[1]+1):
            x.append(z[:,j].double()-z[:,i].double())
            y.append(a[:,i:j].sum(1))
    return torch.stack(x,1),torch.stack(y,1)


def regression(x,y):
    gram=x.T@x
    gram.diagonal().add_(.1*gram.diag().mean().clamp_min(1e-14))
    return torch.linalg.solve(gram,x.T@y)


def components(dx,controls,mode):
    to_action=regression(dx,controls)
    to_state=regression(controls,dx)
    if mode=="forward":
        basis=torch.linalg.svd(to_state,full_matrices=False).Vh.T
        change=to_state@basis
    else:
        basis=to_action
        change=torch.eye(controls.shape[-1],dtype=controls.dtype)
    out=torch.linalg.pinv(basis,rtol=1e-5)
    return basis,change,out


def correct(raw,h,total,system):
    basis,change,out=system
    return ((total@change-(raw-h).double()@basis)@out).to(raw)


def predict(model,h,u,offset,system=None,gain=0):
    start=h[:,-1]
    full=integral(u,offset).cumsum(1)
    prefix=h.shape[1]-1
    if prefix:
        full=full-full[:,prefix-1:prefix]
    ac=model.action_encoder(u)
    path=h
    for j in range(prefix,u.shape[1]):
        q=model.predict(path[:,-3:],ac[:,max(0,j-2):j+1])[:,-1]
        if system is not None and gain:
            q=q+gain*correct(q,start,full[:,j],system)
        path=torch.cat((path,q[:,None]),1)
    return path[:,prefix+1:]


def scores(m,sets,plans,offset,system,gain):
    out={}
    for name,(ids,h,prev,acts,y,dist) in sets.items():
        n,k=acts.shape[:2]
        u=torch.cat((prev[:,None].expand(-1,k,-1,-1),acts[:,:,None]),2).flatten(0,1)
        p=predict(m,h[:,:2].repeat_interleave(k,0),u,offset,system,gain)[:,-1].reshape_as(y)
        out[name]=probe(p,y,dist)
    s,g,u,ids,ok,d=plans
    n,k=u.shape[:2]
    p=predict(m,s.repeat_interleave(k,0),u.flatten(0,1),offset,system,gain)[:,-1].reshape(n,k,-1)
    cost=(p-g).square().mean(-1).numpy()
    out["plan"]={"distance":choose(cost,d)[0].tolist(),"success":choose(cost,ok)[0].tolist()}
    return out


@torch.no_grad()
def run(task):
    blocks=[panel(task,ROOT/v/task/"observations.npz") for v in ("prospective","timing","replication")]
    z,u=(torch.cat([v[k] for v in blocks]) for k in (0,1))
    ids=np.concatenate([v[2] for v in blocks])
    assert len(np.unique(ids))==len(z)
    sets,plans=views(task,ids)
    m=model_for(task,u.shape[-1]//5)
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        offset=torch.as_tensor(f["mean"]/f["sd"]).double()
    # Panels are normalized once per task. Recover physical zero before accumulating.
    for v in ("timing","replication"):
        with np.load(ROOT/v/task/"observations.npz") as f:
            np.testing.assert_allclose((f["mean"]/f["sd"]),offset.numpy(),rtol=1e-5,atol=1e-7)
    dx,controls=intervals(z,integral(u,offset))
    tz,tu,tids=panel(task,HERE/f"fresh-{task}.npz")
    assert set(ids).isdisjoint(tids)
    dtest,utest=intervals(tz,integral(tu,offset))
    actual=scores(m,sets,plans,offset,None,0)
    raw=predict(m,z[:,:1],u,offset)
    out={"ids":{k:v[0] for k,v in sets.items()},"fresh":tids.tolist(),"native":actual,"seeds":{}}
    for seed in (117,941,2027):
        order=torch.randperm(len(z),generator=torch.Generator().manual_seed(seed))
        fit,cal=order[:80],order[80:]
        row={"fit":ids[fit].tolist(),"cal":ids[cal].tolist(),"arms":{}}
        for mode in ("potential","forward","wrong","hold"):
            target=controls[fit].roll(1,0) if mode=="wrong" else controls[fit]
            system=components(dx[fit].flatten(0,1),target.flatten(0,1),mode)
            basis,change,inv=system
            if mode=="hold":
                system=(basis,torch.zeros_like(change),inv)
            total=integral(u[cal],offset).cumsum(1)
            correction=correct(raw[cal],z[cal,:1],total,system)
            # One held-out calibration coefficient in the same latent units as ordinary training.
            gain=((correction*(z[cal,1:]-raw[cal])).sum()/correction.square().sum().clamp_min(1e-12)).clamp(0,1).item()
            stats=scores(m,sets,plans,offset,system,gain)
            stats["gain"]=gain
            stats["action_error"]=(dtest@basis-utest@system[1]).square().mean((1,2)).tolist()
            stats["action_energy"]=(utest@system[1]).square().mean((1,2)).tolist()
            pred=predict(m,tz[:,:1],tu,offset,system,gain)
            stats["roll_mse"]=(pred-tz[:,1:]).square().mean(-1).tolist()
            row["arms"][mode]=stats
        out["seeds"][str(seed)]=row
    out["native"]["roll_mse"]=(predict(m,tz[:,:1],tu,offset)-tz[:,1:]).square().mean(-1).tolist()
    (HERE/f"action-potential-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
