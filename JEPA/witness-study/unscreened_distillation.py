"""Distill rankings for unfiltered counterfactual warm starts from the original logs."""
import json
import sys

import numpy as np
import torch

from conditional_support import distance,scale
from log_dynamics import COHORTS,Dynamics,position,raw_training
from path_order import WAITS,subsets,summarize
from physical_risk import ROOT,OUT,TASKS,BATCHES,features,load,model_for,pair_kernel,trajectory
from task_units import FIELD,error_units


@torch.inference_mode()
def small_search(model,h,g,plan,indices):
    # Each query's two initializations consume exactly the same draws in every round.
    mean=plan.clone()
    std=torch.ones_like(mean)
    gen=[torch.Generator().manual_seed(710369+int(i)) for i in indices]
    q,arms,steps,width=mean.shape
    states=h[:,None,None].expand(q,arms,32,1,-1).reshape(q*arms*32,1,-1)
    initial_moves=None
    for t in range(3):
        noise=torch.stack([torch.randn((32,steps,width),generator=rng) for rng in gen])
        candidates=mean[:,:,None]+std[:,:,None]*noise[:,None]
        candidates[:,:,0]=mean
        if t==0:
            initial_moves=candidates[:,:,1].clone()
        terminal=trajectory(model,states,candidates.reshape(-1,steps,width))[:,-1].reshape(q,arms,32,-1)
        cost=(terminal-g[:,None,None]).square().sum(-1)
        elite=cost.topk(3,largest=False).indices[...,None,None].expand(q,arms,3,steps,width)
        values=candidates.gather(2,elite)
        mean,std=values.mean(2),values.std(2)
    return mean,initial_moves


def gather(task,metadata):
    arrays={k:[] for k in ("eps","h","g","state","actions","cem")}
    for split in COHORTS:
        path=ROOT/split/task
        records=[r for r in metadata["natural"] if r["batch"]==split]
        if not records:
            continue
        with np.load(path/"observations.npz") as d:
            where={ep:i for i,ep in enumerate(d["eps"])}
            ix=np.array([where[r["episode"]] for r in records])
            state=d[FIELD[task]][2*ix]
            if task in ("cube","reacher"):
                state=np.concatenate([state,d["qvel"][2*ix]],axis=1)
            for key,part in zip(arrays,(d["eps"][ix],d["start"][ix],d["goal"][ix],state,d["actions"][ix],
                                     np.load(path/"cem-actions.npy",mmap_mode="r")[ix]),strict=True):
                arrays[key].append(part)
    return {k:np.concatenate(v) for k,v in arrays.items()}


def fit_pair(train,test,target):
    def kernel(x):
        acc=0
        for v,t in zip(x,train,strict=True):
            a=v.reshape(2*len(v),-1)
            b=t.reshape(2*len(t),-1)
            acc+=distance(a,b)/scale(b)
        return pair_kernel(np.exp(-acc/3))
    k=kernel(train)
    sc=np.diag(k).mean()
    assert sc>0
    return kernel(test)@np.linalg.solve(k+np.eye(len(k))*sc,target)


def run(task, additional_query=None):
    torch.set_num_threads(1)
    rows,query=features(task,(*BATCHES,*WAITS))
    meta=load(OUT/f"teacher-{task}.json")
    trajectories,eps,groups=raw_training(task,{r["group"] for r in rows})
    assert eps[:128].tolist()==meta["validation"]["train_episodes"]
    dyn=Dynamics(trajectories[:128],task)
    data=gather(task,meta)
    ids=data["eps"]
    group=ids//101 if task=="pusht" else ids
    assert set(group).isdisjoint(groups)
    rng=np.random.default_rng(490217)
    donors=[rng.choice(np.flatnonzero(group!=gid)) for gid in group]
    a=data["actions"]
    arms=np.stack([a,(a+a[donors])/2],axis=1)
    n,_,steps,dim=arms.shape
    with np.load(ROOT/"prospective"/task/"observations.npz") as src:
        mu,sd=src["mean"],src["sd"]
    u=torch.tensor((arms-mu)/sd,dtype=torch.float32).reshape(n,2,5,-1)
    h=torch.from_numpy(data["h"]).reshape(n,1,-1)
    g=torch.from_numpy(data["g"]).reshape(n,-1)
    model=model_for(task,dim)
    small,random=[],[]
    for j in range(0,n,4):
        end=min(j+4,n)
        v,r=small_search(model,h[j:end],g[j:end],u[j:end],np.arange(j,end))
        small.extend(v.numpy())
        random.extend(r.numpy())
    small=np.array(small).reshape(arms.shape)*sd+mu
    random=np.array(random).reshape(arms.shape)*sd+mu
    state=np.repeat(data["state"],2,axis=0)
    def endpoints(actions):
        return position(task,dyn.simulate(state,actions.reshape(n*2,steps,dim)))
    orig=endpoints(arms)
    alter=error_units(task,endpoints(small),orig,local=True).reshape(n,2)
    noise=error_units(task,endpoints(random),orig,local=True).reshape(n,2)
    full=position(task,dyn.simulate(data["state"],data["cem"]))
    full_move=error_units(task,full,orig[::2],local=True)
    np.testing.assert_allclose(np.log1p(full_move),[r["shift"] for r in meta["natural"]],atol=3e-4,rtol=3e-4)
    # Baseline magnitudes below compare the same teacher and initial state.
    full_edit=((data["cem"]-a)/sd).reshape(n,-1)
    small_edit=((small[:,0]-a)/sd).reshape(n,-1)
    cosine=(small_edit*full_edit).sum(1)/np.maximum(1e-12,np.linalg.norm(full_edit,axis=1)*np.linalg.norm(small_edit,axis=1))
    h_arms=h.repeat_interleave(2,dim=0)
    g_arms=g.repeat_interleave(2,dim=0)
    path=trajectory(model,h_arms,u.reshape(2*n,5,-1))-g_arms[:,None]
    train=[v.reshape(n,2,-1).numpy() for v in (h_arms,g_arms,path)]
    target=np.sign(np.column_stack([np.diff(v,axis=1) for v in (alter,noise)]))
    pred=fit_pair(train,query[:3],target)
    if additional_query is not None:
        saved=load(OUT/f"unscreened-{task}.json")["rows"]
        assert [(r["batch"],r["q"],r["episode"]) for r in rows]==[(r["batch"],r["q"],r["episode"]) for r in saved]
        np.testing.assert_allclose(pred,[[r["small"],r["noise"]] for r in saved],atol=1e-7,rtol=1e-6)
        return fit_pair(train,additional_query,target),len(saved)
    for r,s in zip(rows,pred,strict=True):
        r.update(small=s[0],noise=s[1])
    details=dict(n=n,mean_cosine=cosine.mean(),log_motion_corr=np.corrcoef(np.log1p(alter[:,0]),np.log1p(full_move))[0,1],
                 norm_ratio=np.median(np.linalg.norm(small_edit,axis=1)/np.linalg.norm(full_edit,axis=1)))
    (OUT/f"unscreened-{task}.json").write_text(json.dumps(dict(rows=rows,details=details),allow_nan=False))
    print(task,details,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        rows=[r for t in TASKS for r in load(OUT/f"unscreened-{t}.json")["rows"]]
        result={k:summarize(v,("small","noise"),[("small","fixed_A"),("small","noise")]) for k,v in subsets(rows)}
        (OUT/"unscreened-results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print(result["all"])
    else:
        run(sys.argv[1])
