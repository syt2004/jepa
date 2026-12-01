import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from gradient_conflict import costs
from plan_condition import BASE, DEST, TASK, angle, bank, cases, infer, load, model_for, risk


def freeze():
    assert not list(DEST.glob("*/prediction-sha256.txt"))
    torch.set_num_threads(1)
    _,pack,pairs,actions=cases(TASK,BASE)
    temp=load(BASE.parent/"first-hit"/TASK/"forecast.json")["temperature"]
    model=model_for(TASK,2).requires_grad_(False)
    q=[r["q"] for r in pairs]
    h,g=[torch.from_numpy(np.repeat(pack[k][q],2,axis=0)).reshape(2*len(q),1,-1) for k in ("start","goal")]
    u=torch.tensor((actions-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(len(h),5,-1).requires_grad_(True)
    en,mid=costs(model,h,g,u,temp)
    left=torch.autograd.grad(en.sum(),u,retain_graph=True)[0].flatten(1).double()
    right=torch.autograd.grad(mid.sum(),u)[0].flatten(1).double()
    score=-(F.normalize(left)*F.normalize(right)).sum(1).reshape(-1,2).numpy()
    values=[dict(q=r["q"],episode=r["episode"],risk=s.tolist()) for r,s in zip(pairs,score,strict=True)]
    dest=DEST/"gradient.json"
    dest.write_text(json.dumps(values,allow_nan=False))
    dest.with_suffix(".sha256").write_text(hashlib.sha256(dest.read_bytes()).hexdigest())
    with (BASE/"transition.pt").open("rb") as f:
        net=torch.jit.load(f)
    prior=np.load(BASE/"prior.npz")["state"]
    eps,h,g,edits,decode=bank()
    assert not set(eps)&set(pack["eps"])
    def scale(z):
        return np.median(np.square(z[:,None]-z[None]).sum(-1)[np.triu_indices(len(z),1)])
    hs,gs=scale(h),scale(g)
    poses,goals=[decode(pack[k]) for k in ("start","goal")]
    rec=[]
    assert all(r["logged"] for r in load(DEST/"initial.json"))
    for q,(pose,goal,a) in enumerate(zip(poses,goals,pack["actions"],strict=True)):
        d=((pack["start"][q]-h)**2).sum(1)/hs+((pack["goal"][q]-g)**2).sum(1)/gs
        near=np.argsort(d,kind="stable")[:16]
        x,w=infer(net,prior,pose,goal,[a])
        risks=risk(net,x,a+edits[near],goal)
        rec.append(dict(q=q,episode=int(pack["eps"][q]),prior=float(w["prior"]@risks),
                        both=float(w["both"]@risks),distance=float(np.linalg.norm(angle(pose-goal))),
                        vprior=(w["prior"]@x[:,2:]).tolist(),vboth=(w["both"]@x[:,2:]).tolist()))
    folder=DEST/"natural"
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/"observations.npz",**{k:pack[k] for k in ("actions","eps","goal","start")})
    blob=json.dumps(rec,allow_nan=False).encode()
    (folder/"scores.json").write_bytes(blob)
    (folder/"frozen-sha256.txt").write_text(hashlib.sha256(blob).hexdigest())
    (folder/"inputs-sha256.txt").write_text(hashlib.sha256((folder/"observations.npz").read_bytes()).hexdigest())
    print(len(rec),"natural plans frozen")


if __name__=="__main__":
    freeze()
