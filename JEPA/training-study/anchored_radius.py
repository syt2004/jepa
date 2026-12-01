"""Learn the anchor-goal cost of each plan directly from its single logged outcome."""
import json
import sys
import numpy as np
import torch
from action_moment import collect
from method_pilot import HERE,SEEDS
from trace_offset import assemble,test_sets
from motion_train import choose


def compute(model,past,actions):
    mid=model.predict(past,actions[:,:2])[:,-1:]
    feat=collect(model,torch.cat((past,mid),1),actions)
    pred=model.pred_proj.net[-1](feat.float()).double()
    return feat,pred,(pred-past[:,-1].double()).square().mean(1,keepdim=True)


def branch(model,task,panel,confirm=False,immediate=False):
    ids,pre,prev,acts,_,_=panel
    n,k=acts.shape[:2]
    if immediate:
        goals,physical=panel[4].double(),panel[5]
        past=pre[:,:2].repeat_interleave(k,0)
        ac=torch.cat((prev.repeat_interleave(k,0),acts.reshape(n*k,1,-1)),1)
    else:
        tag="motion-follow-confirm" if confirm else "aligned-follow" if task=="reacher" else "motion-follow"
        with np.load(HERE/f"{tag}-{task}.npz") as d:
            np.testing.assert_array_equal(ids,d["ids"])
            goals=torch.from_numpy(d["end"]).double()
            last=torch.from_numpy(d["action"])
            physical=d["dist"]
        past=pre[:,1:].repeat_interleave(k,0)
        ac=torch.cat((prev[:,-1:].repeat_interleave(k,0),acts.reshape(n*k,1,-1),last.repeat_interleave(k,0)),1)
    f,p,norm=compute(model,past,model.action_encoder(ac))
    cost=(p.reshape_as(goals)[:,:,None]-goals[:,None]).square().mean(-1)
    origin=past[:,-1].double().reshape_as(goals)
    oracle=(goals-origin).square().mean(-1)-norm.reshape(n,k)
    return f,norm,cost,physical,oracle,p.reshape_as(goals),goals,origin


def predictions(x,y,train,val,tests):
    # An intercept contributes the same offset to every plan, but the fitted
    # slope is sensitive to it; fit it without penalty, identically in all arms.
    mu=x[train].mean(0)
    x0=x[train]-mu
    avg=y[train].mean(0)
    u,s,v=torch.linalg.svd(x0,full_matrices=False)
    base=(u.T@(y[train]-avg))
    best=None
    for reg in (.001,.01,.1,1.,10.):
        w=v.T@((s/(s.square()+reg*x0.square().sum(1).mean().clamp_min(1e-12)))[:,None]*base)
        pred=(x[val]-mu)@w+avg
        scale=((pred*y[val]).sum()/pred.square().sum().clamp_min(1e-16)).clamp(0,1)
        loss=float((scale*pred-y[val]).square().mean())
        if best is None or loss<best[0]:
            best=(loss,scale,w)
    return [best[1]*((t-mu)@best[2]+avg) for t in tests]


@torch.no_grad()
def run(task):
    m,z,u,ids,H,E,F,R=assemble(task)
    f,p,norm=compute(m,z[:,:2],m.action_encoder(u))
    y=z[:,3].double()
    residual=(y-z[:,1].double()).square().mean(1,keepdim=True)-norm
    risk=(y-p).square().mean(1,keepdim=True)
    # Only the final factual frame is needed to obtain the signed target.
    panels=test_sets(task,set(ids))
    sets={"primary":panels["natural"]}
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as d:
            sets["confirmation"]=(d["ids"].tolist(),*(torch.from_numpy(d[k]) for k in ("pre","prefix","branches","end")),d["dist"])
    assert all(not set(v[0])&set(ids) for v in sets.values())
    sets.update({"fork_"+k:v for k,v in panels.items()})
    tests=[branch(m,task,s,key=="confirmation",key.startswith("fork_")) for key,s in sets.items()]
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    out={"ids":{k:v[0] for k,v in sets.items()},"splits":{}}
    for seed in SEEDS:
        idx=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val=groups[idx[:80]].flatten(),groups[idx[80:]].flatten()
        wrong=residual.clone()
        for ix in (train,val):
            wrong[ix]=wrong[ix].roll(3,0)
        offs={"learned":predictions(f,residual,train,val,[v[0] for v in tests]),
              "size":predictions(norm,residual,train,val,[v[1] for v in tests]),
              "risk":predictions(f,risk,train,val,[v[0] for v in tests]),
              "wrong":predictions(f,wrong,train,val,[v[0] for v in tests])}
        vector=predictions(f,y-p,train,val,[v[0] for v in tests]+[f])
        moved=p+vector[-1]
        radial=(y-z[:,1].double()).square().mean(1,keepdim=True)-(moved-z[:,1].double()).square().mean(1,keepdim=True)
        nested=predictions(f,radial,train,val,[v[0] for v in tests])
        arr={"train":ids[idx[:80]].tolist(),"cal":ids[idx[80:]].tolist(),"arms":{}}
        for i,(key,_) in enumerate(sets.items()):
            _,_,cost,physical,oracle,p0,targets,origin=tests[i]
            options={k:v[i].reshape_as(oracle) for k,v in offs.items()}
            options.update(native=torch.zeros_like(oracle),observed=oracle)
            for name,offset in options.items():
                c=cost+offset[:,:,None]
                # No goal-dependent preference is changed by this intervention.
                d=c-cost
                assert (d-d[:,:,:1]).abs().max()<1e-10
                got,best=choose(c.numpy(),physical,True)
                center=lambda a:a-a.mean(1,keepdim=True)
                error=center(offset-oracle)
                arr["arms"].setdefault(name,{})[key]={"regret":(got-best).mean(1).tolist(),
                    "radius_error":error.square().mean(1).tolist()}
            pm=p0+vector[i].reshape_as(p0)
            current=(pm[:,:,None]-targets[:,None]).square().mean(-1)
            target=(targets-origin).square().mean(-1)-(pm-origin).square().mean(-1)
            for name,add in (("vector",torch.zeros_like(target)),("joint",nested[i].reshape_as(target))):
                got,best=choose((current+add[:,:,None]).numpy(),physical,True)
                arr["arms"].setdefault(name,{})[key]={"regret":(got-best).mean(1).tolist(),
                    "radius_error":center(add-target).square().mean(1).tolist()}
        out["splits"][str(seed)]=arr
    (HERE/f"anchored-radius-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
