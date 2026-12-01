"""Control finite endpoint energy and action norm on a separate cohort."""
import hashlib
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from gradient_conflict import DEST, ROOT, costs, first, inputs, load, model_for
from first_hit import trace
from physics import environment

BATCH="mean-edit"


def seal(task,batch=BATCH):
    torch.set_num_threads(1)
    dest=DEST/task if batch==BATCH else DEST/task/batch
    dest.mkdir(exist_ok=True)
    _,pack,rows,actions=inputs(task,batch)
    n=2*len(rows)
    q=[r["q"] for r in rows]
    h,g=[torch.from_numpy(np.repeat(pack[k][q],2,axis=0)).reshape(n,1,-1) for k in ("start","goal")]
    model=model_for(task,len(pack["sd"])).requires_grad_(False)
    temp=load(ROOT/"first-hit"/task/"forecast.json")["temperature"]
    u=torch.tensor((actions-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(n,5,-1).requires_grad_(True)
    end,early=costs(model,h,g,u,temp)
    a=F.normalize(torch.autograd.grad(end.sum(),u,retain_graph=True)[0].flatten(1).double())
    b=F.normalize(torch.autograd.grad(early.sum(),u)[0].flatten(1).double())
    c=(a*b).sum(1)
    np.testing.assert_allclose(-c.numpy(),np.array([r["conflict"] for r in load(DEST/task/f"{batch}.json")]).ravel(),atol=2e-5)
    tangent=F.normalize(b-c[:,None]*a).float()
    normal=-a.float()
    u=u.detach()
    end=end.detach()
    found=np.zeros(n,bool)
    plans=np.broadcast_to(actions,(2,*actions.shape)).copy().astype(float)
    flat_out=plans.reshape(2,n,25,-1)
    diagnostics=[None]*n
    for power in range(7):
        ix=np.flatnonzero(~found)
        if not len(ix):
            break
        radius=.25/2**power
        length=radius*np.sqrt(a.shape[1])
        @torch.no_grad()
        def evaluate(idx,degree,sign):
            rad=torch.deg2rad(degree)[:,None]
            move=length*(rad.cos()*normal[idx]+sign*rad.sin()*tangent[idx])
            edited=u[idx]+move.reshape_as(u[idx])
            en,mid=costs(model,h[idx],g[idx],edited,temp)
            return en,mid,edited
        lo=torch.full((len(ix),),30.)
        hi=torch.full_like(lo,80.)
        left=torch.stack([evaluate(ix,lo,s)[0] for s in (-1,1)])
        right=torch.stack([evaluate(ix,hi,s)[0] for s in (-1,1)])
        low=torch.minimum(left,right).amax(0)
        high=torch.minimum(torch.maximum(left,right).amin(0),end[ix]-1e-5*temp)
        valid=low<high
        if not valid.any():
            continue
        idx=ix[valid.numpy()]
        target=((low+high)/2)[valid]
        variants=[]
        for k,sign in enumerate((-1,1)):
            l,r=lo[valid],hi[valid]
            increasing=(left[k,valid]<right[k,valid])
            for _ in range(16):
                m=(l+r)/2
                en,_,_=evaluate(idx,m,sign)
                go_right=(en<target)==increasing
                l=torch.where(go_right,m,l)
                r=torch.where(go_right,r,m)
            variants.append(evaluate(idx,(l+r)/2,sign))
        e0,m0,x0=variants[0]
        e1,m1,x1=variants[1]
        improvement=end[idx]-torch.maximum(e0,e1)
        use=(improvement>0)&((e0-e1).abs()<=.01*improvement)&(m0<m1)
        for edited in (x0,x1):
            rms=(edited-u[idx]).square().mean((1,2)).sqrt()
            torch.testing.assert_close(rms,torch.full_like(rms,radius),atol=3e-7,rtol=1e-5)
        for j in torch.nonzero(use).flatten().tolist():
            i=idx[j]
            found[i]=True
            for k,edited in enumerate((x0,x1)):
                flat_out[k,i]=edited[j].numpy().reshape(25,-1)*pack["sd"]+pack["mean"]
            diagnostics[i]=dict(radius=radius,original=float(end[i]),terminal=[float(e0[j]),float(e1[j])],
                                early=[float(m0[j]),float(m1[j])])
    fp=dest/"matched-moves.npy"
    meta=dest/"matched-scores.json"
    assert not (dest/"matched-replay.json").exists()
    np.save(fp,plans)
    meta.write_text(json.dumps([dict(q=r["q"],episode=r["episode"],arms=diagnostics[2*i:2*i+2])
                                for i,r in enumerate(rows)],allow_nan=False))
    (dest/"matched.sha256").write_text(hashlib.sha256(meta.read_bytes()+fp.read_bytes()).hexdigest())
    print(task,found.sum(),n,"finite matches",flush=True)


def physical(task,batch=BATCH,full=False):
    dest=DEST/task if batch==BATCH else DEST/task/batch
    fp,meta=dest/"matched-moves.npy",dest/"matched-scores.json"
    assert hashlib.sha256(meta.read_bytes()+fp.read_bytes()).hexdigest()==(dest/"matched.sha256").read_text()
    moves=np.load(fp)
    _,pack,rows,actions=inputs(task,batch)
    env,push=environment(task)
    out=[]
    for i,(p,r) in enumerate(zip(load(meta),rows,strict=True)):
        q=r["q"]
        assert (p["q"],p["episode"])==(q,r["episode"])
        assert all(first(task,env,push,pack,q,v) for v in actions[i])
        if full:
            paths=[[trace(task,env,push,pack,q,v) for v in side[i]] for side in moves]
            res=[[p["first"] for p in side] for side in paths]
        else:
            res=[[first(task,env,push,pack,q,v) for v in side[i]] for side in moves]
        for j,d in enumerate(p["arms"]):
            if d is None:
                for k in (0,1):
                    np.testing.assert_equal(moves[k,i,j],actions[i,j])
                    assert res[k][j]
            else:
                old,ends=d["original"],d["terminal"]
                assert abs(ends[0]-ends[1])<=.01*(old-max(ends)) and d["early"][0]<d["early"][1]
        out.append(dict(q=q,episode=r["episode"],first=res))
        if full:
            out[-1]["terminal"]=[[p["terminal"] for p in side] for side in paths]
    output=dest/("full-replay.json" if full else "matched-replay.json")
    if full and (dest/"matched-replay.json").exists():
        assert [{k:v for k,v in r.items() if k!="terminal"} for r in out]==load(dest/"matched-replay.json")
    output.write_text(json.dumps(out))
    print(task,len(out),"pair outcomes",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="full":
        physical(sys.argv[2],sys.argv[3],full=True)
    else:
        {"seal":seal,"physical":physical}[sys.argv[1]](*sys.argv[2:])
