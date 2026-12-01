"""Compare source-adjusted pre-search risk and search gain on opposite cycle shifts."""
import sys

import numpy as np
import torch

from action_bounds import dump, hash_file, optimize
from alias_start import OUT, load
from gradient_conflict import first
from loss import forecast
from physics import environment
from prospective import model_for
from time_warning import TASKS
from time_warning_report import load_runs


@torch.inference_mode()
def components(model, p, plans, h, g, center):
    n, _, _, dim = plans.shape
    u = torch.as_tensor((plans-p["mean"])/p["sd"],dtype=torch.float32).reshape(n*2,5,5*dim)
    z = forecast(model, torch.from_numpy(np.repeat(h,2,axis=0))[:,None],u).numpy().reshape(n,2,-1).astype(float)
    centered = z-center
    radial = np.square(centered).sum(-1)
    angular = -2*(centered*(g-center)[:,None]).sum(-1)
    cost = np.square(z-g[:,None]).sum(-1)
    x = np.stack([radial,angular],axis=-1)
    np.testing.assert_allclose(cost[:,0]-cost[:,1], (x[:,0]-x[:,1]).sum(1),atol=1e-8)
    return x,cost


def fit():
    torch.set_num_threads(1)
    archive = load_runs()
    parts = {k:[] for k in ("retention","gain")}
    config = {}
    for task in TASKS:
        rows = [r for r in archive if r["task"]==task]
        with np.load(OUT/("repeat-"+task)/"input.npz") as z:
            p=dict(z)
        a=np.load(OUT/("time-"+task)/"actions.npy")
        np.testing.assert_equal(p["eps"],[r["episode"] for r in rows])
        model=model_for(task,a.shape[-1])
        center=p["goal"].mean(0,dtype=float)
        x,c=components(model,p,a,p["start"],p["goal"],center)
        np.testing.assert_allclose(np.log1p(c),[r["cost"] for r in rows],atol=2e-4)
        before=np.array([r["before"] for r in rows])>0
        full=(np.array([r["full"] for r in rows])>0).astype(float)
        config[task]=dict(center=center.tolist(),train_groups=[r["group"] for r in rows])
        for k,valid,target in (("retention",before.all(1),full),("gain",np.ones(len(rows),bool),full-before)):
            difference=(x[:,0]-x[:,1])[valid]
            y=(target[:,0]-target[:,1])[valid]
            sd=difference.std(0).clip(1e-8)
            parts[k].append(((difference-difference.mean(0))/sd,y-y.mean()))
            config[task][k]=dict(sd=sd.tolist(),n=len(y))
    for k,blocks in parts.items():
        x=np.concatenate([a for a,b in blocks])
        y=np.concatenate([b for a,b in blocks])
        beta=np.linalg.solve(x.T@x/len(y)+.1*np.eye(2),x.T@y/len(y))
        for task in TASKS:
            config[task][k]["coef"]=(beta/config[task][k]["sd"]).tolist()
    dump(OUT/"value-fit.json",config)


def prepare(task):
    torch.set_num_threads(1)
    cfg=load(OUT/"value-fit.json")[task]
    target=OUT/("value-"+task)
    target.mkdir(exist_ok=True)
    assert not (target/"seal.json").exists()
    source=OUT.parent/"timing"/task/"observations.npz"
    with np.load(source) as z:
        p=dict(z)
    groups=p["eps"]//101 if task=="pusht" else p["eps"]
    rng=np.random.default_rng(941171)
    subset=rng.choice(np.setdiff1d(groups,cfg["train_groups"]),16,replace=False)
    ix=np.array([rng.choice(np.flatnonzero(groups==g)) for g in subset])
    plan=p["actions"][ix]
    a=np.stack([np.roll(plan,-5,axis=1),np.roll(plan,5,axis=1)],axis=1)
    left=rng.integers(0,2,size=len(ix))
    a[left==1]=a[left==1,::-1].copy()
    np.testing.assert_equal(np.roll(a[np.arange(len(ix)),left],5,axis=1),plan)
    model=model_for(task,a.shape[-1])
    x,c=components(model,p,a,p["start"][ix],p["goal"][ix],np.array(cfg["center"]))
    predictions={k:(x[:,0]-x[:,1])@np.array(cfg[k]["coef"]) for k in ("retention","gain")}
    env,push=environment(task)
    rows=[]
    for i,q in enumerate(ix):
        before=[first(task,env,push,p,int(q),u) for u in a[i]]
        rows.append(dict(i=i,q=int(q),episode=int(p["eps"][q]),group=int(groups[q]),left=int(left[i]),
                         before=before,cost=c[i].tolist(),components=x[i].tolist(),
                         **{k:float(s[i]) for k,s in predictions.items()}))
    np.save(target/"actions.npy",a)
    dump(target/"forecast.json",rows)
    dump(target/"seal.json",dict(files={f:hash_file(target/f) for f in ("forecast.json","actions.npy")},
                                 source=hash_file(source),fit=hash_file(OUT/"value-fit.json")))
    print(task, len(rows), sum(all(r["before"]) for r in rows), flush=True)


def search(task,shard,base_seed=863591):
    torch.set_num_threads(1)
    target=OUT/("value-"+task)
    assert all((OUT/("value-"+t)/"seal.json").exists() for t in TASKS)
    seal=load(target/"seal.json")
    source=OUT.parent/"timing"/task/"observations.npz"
    assert hash_file(source)==seal["source"] and hash_file(OUT/"value-fit.json")==seal["fit"]
    assert all(hash_file(target/k)==h for k,h in seal["files"].items())
    with np.load(source) as z:
        p=dict(z)
    a=np.load(target/"actions.npy")
    model=model_for(task,a.shape[-1])
    env,push=environment(task)
    for r in load(target/"forecast.json")[shard::2]:
        i,q=r["i"],r["q"]
        successes=sum(k>0 for k in r["before"])
        if base_seed==349129 and successes==0:
            continue
        if base_seed==717449 and successes!=1:
            continue
        stem="result" if base_seed==863591 else f"repeat-{base_seed}"
        result=target/f"{stem}-{i}.json"
        if result.exists():
            assert load(result)["episode"]==r["episode"]
            continue
        u=optimize(model,p,p["start"][q],p["goal"][q],a[i],base_seed+q,False)
        full=[first(task,env,push,p,q,v) for v in u]
        dump(result,dict(episode=r["episode"],full=full, actions=u.tolist()))
    print(task,shard,"complete",flush=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="fit":
        fit()
    elif mode=="prepare":
        prepare(sys.argv[2])
    elif mode=="search":
        search(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 863591)
