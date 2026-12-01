"""Forecast two equally feasible initializations before either fresh optimization."""
import hashlib
import json
import sys

import numpy as np
import torch

from factual_support import COHORTS
from loss import forecast
from physics import environment
from progress_replay import replay
from task_units import HERE, FIELD, error_units, load, native, model_for, readout

ARMS=("original","reversed")


def prepare(task):
    folder=HERE/"factual-support"/task
    if any((folder/s/"scores.json").exists() or (folder/s/"cem-actions.npy").exists() for s in ARMS):
        raise FileExistsError("Paired forecasts must precede both searches")
    x=load(folder)
    indices=list(range(16))
    if task=="pusht":
        groups=x["eps"]//101
        order=list(dict.fromkeys(groups.tolist()))
        assert len(order)==9
        indices=[np.flatnonzero(groups==g)[k] for k in range(2) for g in order][:16]
    env,push=environment(task)
    def run(i,a):
        goal=native(task,x[FIELD[task]][2*i+1])
        end=replay(task,env,push,x,i,a)
        err=float(error_units(task,end,goal))
        ok=bool(env.eval_state(goal,end)[0]) if task=="pusht" else bool(err<=1 if task=="cube" else err<1)
        return ok,err
    meta=[]
    actions=x["actions"]
    rev=actions.reshape(len(actions),5,5,-1)[:,:,::-1].copy().reshape(actions.shape)
    np.testing.assert_allclose(actions.reshape(len(actions),5,5,-1).astype(float).sum(2),
                               rev.reshape(len(actions),5,5,-1).astype(float).sum(2))
    for i in indices:
        a,ea=run(i,actions[i])
        b,eb=run(i,rev[i])
        meta.append(dict(q=int(i),episode=int(x["eps"][i]),accepted=a and b,initial=[ea,eb],original=a,reversed=b))
    (folder/"pair-eligibility.json").write_text(json.dumps(meta,indent=2))
    selected=[r["q"] for r in meta if r["accepted"]]
    torch.set_num_threads(1)
    model=model_for(task,actions.shape[-1])
    model.requires_grad_(False)
    decode=readout(task,[HERE/c/task for c in COHORTS])
    for name,bank in zip(ARMS,(actions,rev),strict=True):
        dest=folder/name
        dest.mkdir(exist_ok=True)
        result=[]
        for i in selected:
            u=torch.tensor((bank[i]-x["mean"])/x["sd"],dtype=torch.float32).reshape(1,5,-1).requires_grad_()
            h=torch.tensor(x["start"][i]).reshape(1,1,-1)
            g=x["goal"][i:i+1]
            f=forecast(model,h,u)
            cost=(f-torch.from_numpy(g)).square().sum()
            grad,=torch.autograd.grad(cost,u)
            noise=torch.randn(u.shape,generator=torch.Generator().manual_seed(290771+i))
            def direction(v):
                return .25*v/v.square().mean().sqrt().clamp_min(1e-12)
            with torch.no_grad():
                shifts=forecast(model,h.expand(2,1,-1),torch.cat([u-direction(grad),u+direction(noise)]))-f.detach()
            s=error_units(task,decode(g+shifts.numpy()),decode(g),local=True)
            smooth=float(np.mean(np.diff(u.detach().numpy().reshape(25,-1),axis=0)**2))
            result.append(dict(q=i,episode=int(x["eps"][i]),score=float(s[0]),random=float(s[1]),cost=float(cost.detach()),smooth=smooth))
        np.savez_compressed(dest/"observations.npz",eps=x["eps"][selected],actions=bank[selected],
                            start=x["start"][selected],goal=x["goal"][selected])
        blob=json.dumps(result,indent=2,allow_nan=False).encode()
        (dest/"scores.json").write_bytes(blob)
        (dest/"frozen-sha256.txt").write_text(hashlib.sha256(blob).hexdigest())
    print(task,len(meta),len(selected),"paired scores frozen",flush=True)


def optimize(task):
    from cem import main
    for arm in ARMS:
        main(task,prospective=True,pair_arm=arm)


def check(task):
    dest=HERE/"factual-support"/task
    baseline=load(dest)
    env,push=environment(task)
    rows=[]
    meta=json.loads((dest/"pair-eligibility.json").read_text())
    valid=[x for x in meta if x["accepted"]]
    for arm in ARMS:
        obs=load(dest/arm)
        blob=(dest/arm/"scores.json").read_bytes()
        assert hashlib.sha256(blob).hexdigest()==(dest/arm/"prediction-sha256.txt").read_text()==(dest/arm/"frozen-sha256.txt").read_text()
        chosen=np.load(dest/arm/"cem-actions.npy")
        out=[]
        for r,p,ep,a in zip(valid,json.loads(blob),obs["eps"],chosen,strict=True):
            i=r["q"]
            assert p["q"]==i and p["episode"]==r["episode"]==ep
            goal=native(task,baseline[FIELD[task]][2*i+1])
            end=replay(task,env,push,baseline,i,a)
            err=float(error_units(task,end,goal))
            ok=bool(env.eval_state(goal,end)[0]) if task=="pusht" else bool(err<=1 if task=="cube" else err<1)
            out.append(dict(**p,success=ok,error=err))
        rows.append(out)
    result=[dict(original=a,reversed=b,initial=r["initial"]) for a,b,r in zip(*rows,valid,strict=True)]
    (dest/"pair-results.json").write_text(json.dumps(result,indent=2))
    print(task,len(result),sum(a["success"]!=b["success"] for a,b in zip(*rows)),flush=True)


if __name__=="__main__":
    mode,task=sys.argv[1:]
    {"prepare":prepare,"optimize":optimize,"check":check}[mode](task)
