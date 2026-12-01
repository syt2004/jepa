"""Forecast competition between endpoint descent and intermediate goal proximity."""
import hashlib
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from center_contrast import cases
from first_hit import reset, trace
from physical_risk import ROOT, load, model_for
from physics import environment

DEST = ROOT/"gradient-conflict"
PRIMARY = "support-holdout"
BATCHES = (PRIMARY,"equal-source","mean-edit")
SEEDS = (651701,976481)
ARMS = ("original","alternative")


def inputs(task,batch):
    if batch != PRIMARY:
        return cases(task,ROOT/batch)
    folder = ROOT/batch/task
    with np.load(folder/"test.npz") as z:
        pack = dict(z)
    pairs = [r for r in load(folder/"initial.json") if "fraction" in r]
    sides = []
    for arm in ARMS:
        order = {r["q"]:i for i,r in enumerate(load(folder/arm/"scores.json"))}
        indices = [order[r["q"]] for r in pairs]
        with np.load(folder/arm/"observations.npz") as z:
            np.testing.assert_equal(z["eps"][indices],[r["episode"] for r in pairs])
            sides.append(z["actions"][indices])
    return folder,pack,pairs,np.stack(sides,axis=1)


def costs(model,h,g,u,temp):
    path = h
    code = model.action_encoder(u)
    for j in range(5):
        z = model.predict(path[:,-3:],code[:,max(0,j-2):j+1])[:,-1:]
        path = torch.cat([path,z],dim=1)
    distances = (path[:,1:]-g).square().sum(-1)
    early = -temp*torch.logsumexp(-distances[:,:4]/temp,dim=1)
    return distances[:,-1], early


def seal(task):
    torch.set_num_threads(1)
    dest = DEST/task
    dest.mkdir(exist_ok=True)
    temp = load(ROOT/"first-hit"/task/"forecast.json")["temperature"]
    model = None
    for batch in BATCHES:
        _,pack,rows,actions = inputs(task,batch)
        if model is None:
            model = model_for(task,len(pack["sd"])).requires_grad_(False)
        q = [r["q"] for r in rows]
        h,g = [torch.from_numpy(np.repeat(pack[k][q],2,axis=0)).reshape(2*len(q),1,-1) for k in ("start","goal")]
        u = torch.tensor((actions-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(len(h),5,-1).requires_grad_(True)
        end,early = costs(model,h,g,u,temp)
        a = torch.autograd.grad(end.sum(),u,retain_graph=True)[0].flatten(1).double()
        b = torch.autograd.grad(early.sum(),u)[0].flatten(1).double()
        an,bn = F.normalize(a),F.normalize(b)
        cosine = (an*bn).sum(1)
        tangent = F.normalize(bn-cosine[:,None]*an)
        assert (a.norm(dim=1)>1e-8).all() and (b.norm(dim=1)>1e-8).all() and cosine.abs().max()<.9999999
        step = .25*np.sqrt(a.shape[1]/2)
        protect,erase = [step*(-an+v*tangent) for v in (-1,1)]
        torch.testing.assert_close((protect*a).sum(1),(erase*a).sum(1))
        torch.testing.assert_close(protect.norm(dim=1),erase.norm(dim=1))
        assert ((protect*b).sum(1)<(erase*b).sum(1)).all()
        with torch.no_grad():
            values = [end,early,-cosine]
            variants = []
            for move in (protect,erase):
                edited = u+move.float().reshape_as(u)
                pred = costs(model,h,g,edited,temp)
                values.extend(pred)
                variants.append(edited.numpy().reshape(actions.shape)*pack["sd"]+pack["mean"])
            table = [dict(q=r["q"],episode=r["episode"],**{k:val.reshape(-1,2)[i].tolist()
                     for k,val in zip(("terminal","early","conflict","protect_end","protect_early","erase_end","erase_early"),values)})
                     for i,r in enumerate(rows)]
        path=dest/f"{batch}.json"
        blob=json.dumps(table,allow_nan=False).encode()
        if path.exists():
            assert path.read_bytes()==blob
        else:
            path.write_bytes(blob)
        if batch==PRIMARY:
            path=dest/"moves.npy"
            if path.exists():
                np.testing.assert_equal(np.load(path),variants)
            else:
                np.save(path,variants)
    paths=[dest/f"{b}.json" for b in BATCHES]+[dest/"moves.npy"]
    digest=hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    stamp=dest/"sha256.txt"
    if stamp.exists():
        assert stamp.read_text()==digest
    else:
        stamp.write_text(digest)


def first(task,env,push,pack,q,action):
    reset(task,env,push,pack,q,True)
    for j,u in enumerate(action,1):
        _,_,done,trunc,_=env.step(u.astype(np.float64) if task=="pusht" else u)
        assert not trunc
        if done:
            return j
    return 0


def physical(task):
    dest=DEST/task
    paths=[dest/f"{b}.json" for b in BATCHES]+[dest/"moves.npy"]
    assert hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()==(dest/"sha256.txt").read_text()
    moves=np.load(dest/"moves.npy")
    folder,pack,pairs,actions=inputs(task,PRIMARY)
    env,push=environment(task)
    tables = [load(folder/f"physical-{s}.json") for s in SEEDS]
    raw = [[np.load(folder/arm/f"seed-{s}-actions.npy") for arm in ARMS] for s in SEEDS]
    indices = [[{r["q"]:i for i,r in enumerate(table[arm])} for arm in ARMS] for table in tables]
    output=[]
    for i,r in enumerate(pairs):
        q=r["q"]
        initial=[first(task,env,push,pack,q,act) for act in actions[i]]
        assert all(initial)
        altered=[[first(task,env,push,pack,q,act) for act in variant[i]] for variant in moves]
        outcomes=[]
        for k,table in enumerate(tables):
            sides=[]
            for j,arm in enumerate(ARMS):
                ix=indices[k][j][q]
                old=table[arm][ix]
                assert old["episode"]==r["episode"]
                path=trace(task,env,push,pack,q,raw[k][j][ix],old["error"],old["failed"])
                sides.append(path["first"])
            outcomes.append(sides)
        output.append(dict(q=q,episode=r["episode"],initial=initial,altered=altered,after=outcomes))
    (dest/"replay.json").write_text(json.dumps(output,allow_nan=False))
    print(task,len(output),"verified pairs",flush=True)


if __name__=="__main__":
    {"seal":seal,"physical":physical}[sys.argv[1]](sys.argv[2])
