"""Matched offline fitting of a positive diagonal latent metric on achieved prefix goals."""
import sys
import numpy as np
import torch
from torch.nn import functional as F

from alias_start import OUT, dump, load
from optimizer_memory import ROOT
from path_margin_report import describe, weights
from physical_risk import trajectory
from prospective import model_for


def group(task,eps):
    return np.asarray(eps)//101 if task=="pusht" else np.asarray(eps)


@torch.no_grad()
def bank(task,model,excluded):
    anchors,actions,episodes=[],[],[]
    seen=set(excluded)
    for batch in ("timing","prospective"):
        with np.load(ROOT/batch/task/"observations.npz") as z:
            for i,g in enumerate(group(task,z["eps"])):
                if g in seen:
                    continue
                seen.add(g)
                episodes.append(int(z["eps"][i]))
                anchors.append(z["anchors"][i])
                actions.append((z["actions"][i]-z["mean"])/z["sd"])
    anchors=torch.tensor(np.stack(anchors),dtype=torch.float32)
    action=torch.tensor(np.stack(actions),dtype=torch.float32).reshape(len(anchors),5,-1)
    rng=np.random.default_rng(658319)
    original=trajectory(model,anchors[:,:1],action)
    variants=[]
    for k in range(1,6):
        donors=(np.arange(len(anchors))+rng.integers(1,len(anchors),size=len(anchors)))%len(anchors)
        u=action.clone()
        u[:,k:]=action[donors,k:]
        variants.append(trajectory(model,anchors[:,:1],u))
    return original[:,None].expand(-1,5,-1,-1),torch.stack(variants,dim=1),anchors[:,1:],episodes


def train(x,g,minimum):
    # Choose examples before fitting; every cell uses the same episodes and prefix times.
    rng=np.random.default_rng(413797)
    d=x.shape[-1]
    logw=torch.zeros(d,requires_grad=True)
    logt=torch.tensor(0.,requires_grad=True)
    ref=float(g.var(0).mean().clamp_min(1e-6))
    optimizer=torch.optim.Adam([logw,logt],lr=.025)
    for _ in range(200):
        ix=rng.choice(len(g), min(24,len(g)),replace=False)
        k=rng.integers(0,5,size=len(ix))
        path=x[ix,k] if minimum else x[ix,k,-1:]
        target=g[ix,k]
        dif=(path[:,:,None,:]-target[None,None,:,:]).square()
        distances=(dif@torch.softmax(logw,dim=0))/ref
        logits=-distances.min(1).values*logt.clamp(-5,5).exp()
        loss=F.cross_entropy(logits,torch.arange(len(ix)))+.001*logw.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return torch.softmax(logw.detach(),dim=0)*d,float(logt.detach())


def run(task):
    torch.set_num_threads(1)
    folder=ROOT/"factual-support"/task
    with np.load(folder/"observations.npz") as z:
        p=dict(z)
    excluded=set(group(task,p["eps"]))|{r["group"] for r in load(OUT/("suffix-"+task)/"forecast.json")}
    model=model_for(task,len(p["sd"])).requires_grad_(False)
    original,edited,goals,eps=bank(task,model,excluded)
    assert not set(group(task,eps))&excluded
    fits={}
    heads={"endpoint":torch.ones(goals.shape[-1]),"path":torch.ones(goals.shape[-1])}
    for metric in ("endpoint","path"):
        for suffix,x in (("same",original),("changed",edited)):
            name=f"{metric}_{suffix}"
            w,t=train(x,goals,metric=="path")
            heads[name]=w
            fits[name]=dict(w=w.tolist(),log_temperature=t)
    final=np.load(folder/"cem-actions.npy")
    result=[]
    for r in load(OUT/f"{task}-suffix.json"):
        q,k=r["q"],r["hit"]
        a=np.repeat(p["actions"][q:q+1],8,axis=0)
        a[1:,k:]=p["actions"][r["donors"],k:]
        raw=np.concatenate([a,final[q:q+1]])
        u=torch.tensor((raw-p["mean"])/p["sd"],dtype=torch.float32).reshape(9,5,-1)
        h=torch.from_numpy(p["start"][q]).reshape(1,1,-1).expand(9,1,-1)
        dist=(trajectory(model,h,u)-torch.from_numpy(p["goal"][q]).reshape(1,1,-1)).square()
        table={}
        for name,w in heads.items():
            all_costs=dist@w
            scores=(all_costs.min(1).values if name.startswith("path") else all_costs[:,-1]).numpy()
            if name=="endpoint":
                np.testing.assert_allclose(scores,r["costs"],atol=1e-4,rtol=1e-4)
            tol=1e-4*max(1.,max(scores))
            rank=np.where(abs(scores[:8]-scores[-1])<=tol,.5,(scores[:8]<scores[-1]).astype(float))
            table[name]=dict(rank=float(rank.mean()),spread=bool(np.ptp(scores[:8])>tol))
        result.append(dict(q=q,episode=r["episode"],task=task,group=int(group(task,r["episode"])),
                           failed=(r["search_hit"]==0),metrics=table))
    dump(OUT/f"{task}-trained.json",dict(episodes=eps,heads=fits,rows=result))


def report():
    all_rows=[]
    for task in ("tworooms","pusht","reacher","cube"):
        all_rows+=load(OUT/f"{task}-trained.json")["rows"]
    output={}
    for t in ("all","tworooms","pusht","reacher","cube"):
        rows=[r for r in all_rows if t=="all" or r["task"]==t]
        failed=[r for r in rows if r["failed"]]
        w=weights(failed)
        wn=w/w.sum(1,keepdims=True)
        names=failed[0]["metrics"]
        ranks={k:np.array([r["metrics"][k]["rank"] for r in failed]) for k in names}
        d={k:dict(rank=describe(wn@v),spread=sum(r["metrics"][k]["spread"] for r in rows)) for k,v in ranks.items()}
        for comp in ("path_same","endpoint","path"):
            d["gain_vs_"+comp]=describe(wn@(ranks["path_changed"]-ranks[comp]))
        output[t]=dict(n=len(rows),failed=len(failed),scores=d)
    dump(OUT/"training-summary.json",output)


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        run(sys.argv[1])
