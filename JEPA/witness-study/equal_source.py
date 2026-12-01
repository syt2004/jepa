"""Prospective evaluation of exchangeable, physically successful alternatives."""
import hashlib
import json
import sys

import numpy as np
import torch

import plan_probability as planning
from conditional_support import distance,scale
from data import read
from log_dynamics import Dynamics,position,raw_training
from physical_risk import BATCHES,OUT,ROOT,TASKS,features,load,model_for,trajectory
from support_holdout import group,old_paths
from task_units import error_units
from unscreened_distillation import fit_pair,gather

DEST=ROOT/"equal-source"
SEEDS=(423761,807371)
ARMS=("a","b")


def prepare(task):
    folder=DEST/task
    folder.mkdir(exist_ok=True)
    dest=folder/"test.npz"
    if dest.exists():
        return
    teacher=load(OUT/f"teacher-{task}.json")
    excluded={r["group"] for r in teacher["rows"]}
    excluded.update(group(task,np.array([r["episode"] for r in teacher["natural"]])))
    for k in ("train_episodes","test_episodes"):
        excluded.update(group(task,np.array(teacher["validation"][k])))
    previous=set()
    for path in old_paths(task):
        with np.load(path/"observations.npz") as z:
            previous.update(z["eps"])
    for batch in ("probability","support-holdout"):
        with np.load(ROOT/batch/task/"test.npz") as z:
            previous.update(z["eps"])
            excluded.update(group(task,z["eps"]))
    def select(lengths):
        ids=np.flatnonzero(lengths>=26)
        ids=ids[~np.isin(ids,list(previous)) & ~np.isin(group(task,ids),list(excluded))]
        groups=group(task,ids)
        rng=np.random.default_rng(412867)
        available=np.unique(groups)
        chosen=rng.choice(available,min(len(available),20) if task=="pusht" else 20,replace=False)
        return np.array([rng.choice(ids[groups==g]) for g in chosen])
    frames,a,_,_,eps,idx,state=read(task,episode_selector=select)
    assert len(np.unique(group(task,eps)))==len(eps) and set(group(task,eps)).isdisjoint(excluded)
    assert len(eps)==(12 if task=="pusht" else 20)
    assert set(eps).isdisjoint(previous)
    torch.set_num_threads(1)
    m=model_for(task,a.shape[-1])
    with torch.inference_mode():
        zs=[]
        for part in np.array_split(frames,5):
            x=torch.from_numpy(part).permute(0,1,4,2,3).float()/255
            x=(x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
            zs.append(m.encode({"pixels":x})["emb"].numpy())
    z=np.concatenate(zs)
    with np.load(ROOT/"prospective"/task/"observations.npz") as ref:
        mu,sd=ref["mean"],ref["sd"]
    np.savez_compressed(dest,start=z[:,0],goal=z[:,-1],eps=eps,idx=idx,actions=a,mean=mu,sd=sd,**state)
    print(task,len(eps),"held-out queries",flush=True)


def make_pairs(task, destination=DEST, coin_seed=914083, order_seed=38179):
    folder=destination/task
    if (folder/"initial.json").exists():
        return
    with np.load(folder/"test.npz") as z:
        pack=dict(z)
    with np.load(ROOT/"support-holdout"/task/"test.npz") as z:
        donors=z["actions"]
        assert set(group(task,z["eps"])).isdisjoint(group(task,pack["eps"]))
    env,push=planning.environment(task)
    records,actions=[],[]
    rng_coin=np.random.default_rng(coin_seed)
    dist=lambda a,b:float(np.sqrt(np.mean(((a-b)/pack["sd"])**2)))
    for q,nominal in enumerate(pack["actions"]):
        ok,e=planning.check_plan(task,env,push,pack,q,nominal)
        r=dict(q=q,episode=int(pack["eps"][q]),logged=ok,error=e)
        records.append(r)
        order=np.random.default_rng(order_seed+q).choice(len(donors),16,replace=False)
        flip=rng_coin.integers(2)
        if not ok:
            continue
        for frac in (.5,.25,.125):
            pool=[]
            for j in order:
                a=nominal+frac*(donors[j]-nominal)
                if dist(nominal,a)<=.001 or (pool and dist(a,pool[0][0])<=.001):
                    continue
                ok,err=planning.check_plan(task,env,push,pack,q,a)
                if ok:
                    pool.append((a,int(j),err))
                if len(pool)==2:
                    if flip:
                        pool.reverse()
                    r.update(fraction=frac,donors=[v[1] for v in pool],initial_error=[v[2] for v in pool],
                             rms=dist(pool[0][0],pool[1][0]))
                    actions.append([v[0] for v in pool])
                    break
            if len(pool)==2:
                break
    ix=[r["q"] for r in records if "fraction" in r]
    if ix:
        actions=np.array(actions)
    else:
        actions=np.empty((0,2,*pack["actions"].shape[1:]))
    for j,arm in enumerate(ARMS):
        p=folder/arm
        p.mkdir(exist_ok=True)
        np.savez_compressed(p/"observations.npz",eps=pack["eps"][ix],start=pack["start"][ix],
                            goal=pack["goal"][ix],actions=actions[:,j])
    (folder/"initial.json").write_text(json.dumps(records,indent=2,allow_nan=False))
    print(task,len(ix),"exchangeable pairs",flush=True)


def encode(model,h,g,actions,mu,sd):
    n=len(h)
    u=torch.tensor((actions-mu)/sd,dtype=torch.float32).reshape(n,5,-1)
    h=torch.from_numpy(h).reshape(n,1,-1)
    g=torch.from_numpy(g).reshape(n,1,-1)
    return [v.reshape(n,-1).numpy() for v in (h,g,trajectory(model,h,u)-g)]


def score(task):
    torch.set_num_threads(1)
    folder=DEST/task
    if any(folder.rglob("prediction-sha256.txt")):
        raise RuntimeError("Search has started")
    rows=[r for r in load(folder/"initial.json") if "fraction" in r]
    meta=load(OUT/f"teacher-{task}.json")
    with np.load(folder/"test.npz") as z:
        mu,sd=z["mean"],z["sd"]
    arrays=gather(task,meta)
    model=model_for(task,len(mu))
    anchors=encode(model,arrays["h"],arrays["g"],arrays["actions"],mu,sd)
    old,old_inputs=features(task)
    full_groups={r["group"] for r in meta["rows"]}
    trajectories,eps,_=raw_training(task,full_groups)
    assert eps[:128].tolist()==meta["validation"]["train_episodes"]
    dynamics=Dynamics(trajectories[:128],task)
    edit=arrays["cem"]-arrays["actions"]
    target=np.array([np.diff(r["error"],axis=1).mean() for r in old])
    assert set(group(task,np.array([r["episode"] for r in rows]))).isdisjoint(
        full_groups|set(group(task,eps))|set(group(task,arrays["eps"])))
    vals,views=[],[]
    random=np.random.default_rng(47119).choice(len(edit),8,replace=False)
    for arm in ARMS:
        with np.load(folder/arm/"observations.npz") as z:
            a=z["actions"]
            np.testing.assert_equal(z["eps"],[r["episode"] for r in rows])
            view=encode(model,z["start"],z["goal"],a,mu,sd) if len(a) else []
        views.append(view)
        if not len(a):
            vals.append([])
            continue
        ctx=sum(distance(v,b)/scale(b) for v,b in zip(view,anchors,strict=True))
        near=np.argsort(ctx,kind="stable",axis=1)[:,:8]
        preds=[]
        for bank in (near,np.broadcast_to(random,near.shape)):
            index=bank.ravel()
            plans=np.repeat(a,8,axis=0)
            start=arrays["state"][index]
            nominal=position(task,dynamics.simulate(start,plans))
            moved=position(task,dynamics.simulate(start,plans+edit[index]))
            preds.append(np.log1p(error_units(task,moved,nominal,local=True)).reshape(len(a),8).mean(1))
        vals.append(np.stack(preds,axis=1))
    if rows:
        query=[np.stack(p,axis=1) for p in zip(*views,strict=True)]
        diff=fit_pair(old_inputs[:3],query,target)
    for j,arm in enumerate(ARMS):
        scores=[dict(q=r["q"],episode=r["episode"],local=float(vals[j][i,0]),fixed=float(vals[j][i,1]),
                     supervised=float((j-.5)*diff[i]),margin=r["initial_error"][j])
                for i,r in enumerate(rows)]
        p=folder/arm
        content=json.dumps(scores,indent=2,allow_nan=False).encode()
        (p/"scores.json").write_bytes(content)
        (p/"frozen-sha256.txt").write_text(hashlib.sha256(content).hexdigest())
        inputs=(p/"observations.npz").read_bytes()
        (p/"inputs-sha256.txt").write_text(hashlib.sha256(inputs).hexdigest())
    print(task,"sealed",len(rows),flush=True)


if __name__=="__main__":
    mode,task=sys.argv[1:3]
    if mode=="prepare":
        prepare(task)
        make_pairs(task)
        score(task)
    elif mode=="evaluate":
        for arm in ARMS:
            p=DEST/task/arm
            assert hashlib.sha256((p/"observations.npz").read_bytes()).hexdigest()==(p/"inputs-sha256.txt").read_text()
        planning.ARMS=ARMS
        planning.OUT=DEST
        planning.evaluate(task,int(sys.argv[3]))
