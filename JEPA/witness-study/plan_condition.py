"""Fresh successful starts and an inverse-dynamics check using only original Reacher data."""
import hashlib
import json
import sys

import numpy as np
import torch

from data import read
from equal_source import ROOT, make_pairs, model_for
from center_contrast import cases
from physical_risk import load
from log_dynamics import Dynamics, raw_training
from task_units import readout

TASK="reacher"
BASE=ROOT/"plan-condition"
DEST=BASE/TASK
SEEDS=(328493,869761)


class Transition(torch.nn.Module):
    def __init__(self,dyn):
        super().__init__()
        self.net=dyn.net
        for k in ("xm","xs","um","us","dm","ds"):
            self.register_buffer(k,getattr(dyn,k))

    def forward(self,x,u):
        inp=torch.cat(((x-self.xm)/self.xs,(u-self.um)/self.us),dim=-1)
        return x+self.net(inp)*self.ds+self.dm


def train():
    torch.set_num_threads(1)
    BASE.mkdir(exist_ok=True)
    traj,eps,_=raw_training(TASK,set())
    assert max(eps)<650
    dyn=Dynamics(traj[:128],TASK)
    rng=np.random.default_rng(390127)
    prior=np.concatenate([x[rng.choice(len(x)-25,4,replace=False)] for x,_ in traj[:128]])
    with (BASE/"transition.pt").open("wb") as f:
        torch.jit.save(torch.jit.trace(Transition(dyn).eval(),(torch.zeros(1,4),torch.zeros(1,2))),f)
    np.savez(BASE/"prior.npz",state=prior,episodes=eps[:128])


def angle(x):
    return np.arctan2(np.sin(x),np.cos(x))


@torch.inference_mode()
def rollout(net,x,action):
    x=torch.tensor(x,dtype=torch.float32)
    a=torch.tensor(action,dtype=torch.float32)
    out=[]
    for t in range(25):
        x=net(x,a[:,t])
        out.append(x[:,:2])
    return torch.stack(out,dim=1).numpy()


def risk(net,start,plans,goal):
    n=len(start)
    s=np.repeat(start,len(plans),axis=0)
    a=np.tile(plans,(n,1,1))
    z=rollout(net,s,a)
    miss=np.abs(angle(z-goal)).max(-1).min(-1)
    return (-np.expm1(-.5*(miss/.05)**2)).reshape(n,len(plans)).mean(1)


def posterior(err):
    log_weights=-.5*(np.maximum(np.abs(err)-.05,0)/.05)**2
    values=log_weights.reshape(len(err),-1).sum(1)
    w=np.exp(values-values.max())
    return w/w.sum()


def bank():
    paths=[ROOT/b/TASK for b in ("prospective","timing","task-units","factual-support")]
    decode=readout(TASK,paths)
    book=[]
    for path in paths:
        with np.load(path/"observations.npz") as z:
            edits=np.load(path/"cem-actions.npy")-z["actions"]
            book.extend(zip(z["eps"],z["start"],z["goal"],edits,strict=True))
    eps,h,g,edits=map(np.asarray,zip(*book))
    assert len(set(eps))==len(eps)
    return eps,h.reshape(len(eps),-1),g.reshape(len(eps),-1),edits,decode


def infer(net,prior,pose,goal,actions):
    nearest=np.argsort((angle(prior[:,:2]-pose)**2).sum(1),kind="stable")[:64]
    start=np.column_stack((np.tile(pose,(64,1)),prior[nearest,2:]))
    errors=np.stack([angle(rollout(net,start,np.repeat(a[None],64,axis=0))[:,-1]-goal) for a in actions],axis=1)
    weights=dict(prior=np.full(64,1/64),both=posterior(errors))
    for side,key in enumerate(("own_a","own_b")[:len(actions)]):
        weights[key]=posterior(errors[:,side])
    return start,weights


def freeze():
    assert not list(DEST.glob("*/prediction-sha256.txt"))
    torch.set_num_threads(1)
    with (BASE/"transition.pt").open("rb") as f:
        net=torch.jit.load(f)
    prior=np.load(BASE/"prior.npz")["state"]
    _,pack,rows,actions=cases(TASK,BASE)
    eps,h,g,edits,decode=bank()
    train_eps=np.load(BASE/"prior.npz")["episodes"]
    assert set(pack["eps"]).isdisjoint(eps) and set(pack["eps"]).isdisjoint(train_eps)
    def scale(z):
        return np.median(np.square(z[:,None]-z[None]).sum(-1)[np.triu_indices(len(z),1)])
    hs,gs=scale(h),scale(g)
    poses,goals=[decode(pack[k].reshape(len(pack["eps"]),-1)) for k in ("start","goal")]
    scores=[[],[]]
    latent=[]
    for i,row in enumerate(rows):
        q=row["q"]
        d=((pack["start"][q]-h)**2).sum(1)/hs+((pack["goal"][q]-g)**2).sum(1)/gs
        near=np.argsort(d,kind="stable")[:16]
        x,w=infer(net,prior,poses[q],goals[q],actions[i])
        cov={k:(v@x[:,2:]).tolist() for k,v in w.items()}
        latent.append(dict(q=q,episode=row["episode"],pose=poses[q].tolist(),goal=goals[q].tolist(),
                           velocity=cov,ess=float(1/(w["both"]**2).sum()),donors=eps[near].tolist()))
        for side,a in enumerate(actions[i]):
            risks=risk(net,x,a+edits[near],goals[q])
            scores[side].append(dict(q=q,episode=row["episode"],both=float(w["both"]@risks),
                                     prior=float(w["prior"]@risks),own=float(w[("own_a","own_b")[side]]@risks),
                                     distance=float(np.linalg.norm(angle(poses[q]-goals[q])))))
    for arm,table in zip(("a","b"),scores):
        folder=DEST/arm
        blob=json.dumps(table,allow_nan=False).encode()
        (folder/"scores.json").write_bytes(blob)
        (folder/"frozen-sha256.txt").write_text(hashlib.sha256(blob).hexdigest())
        (folder/"inputs-sha256.txt").write_text(hashlib.sha256((folder/"observations.npz").read_bytes()).hexdigest())
    blob=json.dumps(latent,allow_nan=False).encode()
    (DEST/"observer.json").write_bytes(blob)
    (DEST/"observer.sha256").write_text(hashlib.sha256(blob).hexdigest())
    print(len(rows),"frozen",flush=True)


def prepare():
    DEST.mkdir(parents=True,exist_ok=True)
    if not (DEST/"test.npz").exists():
        used=set()
        for name in ("observations.npz","test.npz"):
            for p in ROOT.glob(f"**/reacher/{name}"):
                if BASE not in p.parents:
                    with np.load(p) as z:
                        used.update(z["eps"])
        def select(lengths):
            pool=[i for i in range(650,768) if i not in used and lengths[i]>=26]
            return np.random.default_rng(913627).choice(pool,32,replace=False)
        frames,a,_,_,eps,idx,state=read(TASK,episode_selector=select,episode_limit=768)
        assert not set(eps)&used and len(set(eps))==32
        model=model_for(TASK,2)
        torch.set_num_threads(1)
        with torch.no_grad():
            zs=[]
            for part in np.array_split(frames,8):
                x=torch.from_numpy(part).permute(0,1,4,2,3).float()/255
                x=(x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
                zs.append(model.encode({"pixels":x})["emb"].numpy())
        z=np.concatenate(zs)
        with np.load(ROOT/"prospective"/TASK/"observations.npz") as ref:
            np.savez_compressed(DEST/"test.npz",start=z[:,0],goal=z[:,1],actions=a,eps=eps,
                                idx=idx,mean=ref["mean"],sd=ref["sd"],**state)
    make_pairs(TASK,BASE,coin_seed=694879,order_seed=438019)


if __name__=="__main__":
    if sys.argv[1]=="search":
        from cem import main as search
        arm,seed=sys.argv[2],int(sys.argv[3])
        assert seed in SEEDS and arm in ("a","b","natural")
        folder=DEST/arm
        assert hashlib.sha256((folder/"observations.npz").read_bytes()).hexdigest()==(folder/"inputs-sha256.txt").read_text()
        assert not (folder/f"seed-{seed}-actions.npy").exists()
        search(TASK,prospective=True,pair_repeat_seed=seed,audit_folder=folder)
    else:
        {"prepare":prepare,"train":train,"freeze":freeze}[sys.argv[1]]()
