"""Independent prospective validation of the simple initial-cost choice on new episodes."""
import sys
import numpy as np
import torch

from alias_start import OUT, dump, hash_file, load
from action_bounds import optimize
from data import read
from gradient_conflict import first
from loss import forecast
from optimizer_memory import ROOT
from physics import environment
from prospective import model_for
from suffix_search import group

SEEDS=(691207,347843)


def prepare(task):
    torch.set_num_threads(1)
    dest=OUT/("repeat-"+task)
    dest.mkdir(exist_ok=True)
    assert not (dest/"seal.json").exists()
    used=set()
    for name in ("observations.npz","test.npz","fresh.npz"):
        for f in ROOT.glob(f"**/{task}/{name}"):
            with np.load(f) as z:
                used.update(map(int,z["eps"]))
    with np.load(ROOT/"factual-support"/task/"observations.npz") as z:
        donors,mean,sd=z["actions"],z["mean"],z["sd"]
        excluded=set(group(task,z["eps"]))
    excluded.update(r["group"] for r in load(OUT/("suffix-"+task)/"forecast.json"))
    def select(lengths):
        rng=np.random.default_rng(487021)
        ix=np.arange(len(lengths))
        ok=(lengths>=26)&~np.isin(ix,list(used))&~np.isin(group(task,ix),list(excluded))
        if task=="pusht":
            groups=group(task,ix)
            eligible=np.unique(groups[ok])
            return np.array([rng.choice(ix[ok&(groups==g)]) for g in rng.choice(eligible,28,replace=False)])
        return rng.choice(ix[ok&(ix>=768)],28,replace=False)
    pixels,actions,_,_,eps,idx,state=read(task,episode_selector=select,episode_limit=1024)
    assert not used&set(eps) and not excluded&set(group(task,eps)) and len(set(group(task,eps)))==28
    model=model_for(task,len(sd))
    embeds=[]
    with torch.no_grad():
        for section in np.array_split(pixels,7):
            x=torch.from_numpy(section).permute(0,1,4,2,3).float()/255
            x=(x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
            embeds.append(model.encode({"pixels":x})["emb"].numpy())
    emb=np.concatenate(embeds)
    pack=dict(start=emb[:,0],goal=emb[:,1],actions=actions,eps=eps,idx=idx,mean=mean,sd=sd,**state)
    env,push=environment(task)
    rng=np.random.default_rng(644581)
    rows,starts=[],[]
    for q,a in enumerate(actions):
        k=first(task,env,push,pack,q,a)
        row=dict(q=q,episode=int(eps[q]),group=int(group(task,eps[q])),k=k)
        rows.append(row)
        if not 0<k<25 or len(starts)>=12:
            continue
        indices=rng.choice(len(donors),2,replace=False)
        v=np.repeat(a[None],2,axis=0)
        v[:,k:]=donors[indices,k:]
        assert np.all(v[0,:k]==v[1,:k]) and not np.array_equal(v[0],v[1])
        assert all(first(task,env,push,pack,q,u)==k for u in v)
        with torch.no_grad():
            u=torch.tensor((v-mean)/sd,dtype=torch.float32).reshape(2,5,-1)
            h=torch.from_numpy(emb[q,0]).reshape(1,1,-1).expand(2,1,-1)
            c=(forecast(model,h,u)-torch.from_numpy(emb[q,1]).reshape(1,-1)).square().sum(-1)
        row.update(index=len(starts),cost=c.tolist(),donors=indices.tolist())
        starts.append(v)
    np.savez_compressed(dest/"input.npz",**pack)
    np.save(dest/"starts.npy",starts)
    dump(dest/"forecast.json",rows)
    dump(dest/"seal.json",{f:hash_file(dest/f) for f in ("input.npz","starts.npy","forecast.json")})
    print(task,len(rows),len(starts),"new episodes and predictions sealed",flush=True)


def run(task,seed):
    assert seed in SEEDS
    torch.set_num_threads(1)
    dest=OUT/("repeat-"+task)
    assert all(hash_file(dest/k)==v for k,v in load(dest/"seal.json").items())
    with np.load(dest/"input.npz") as z:
        p=dict(z)
    starts=np.load(dest/"starts.npy")
    env,push=environment(task)
    model=model_for(task,len(p["sd"]))
    for r in load(dest/"forecast.json"):
        if "index" not in r:
            continue
        i,q,k=r["index"],r["q"],r["k"]
        output=dest/f"search-{seed}-{i}.json"
        if output.exists():
            assert load(output)["episode"]==r["episode"]
            continue
        plans=optimize(model,p,p["start"][q],p["goal"][q],starts[i],seed+i,False)
        matrix=[[first(task,env,push,p,q,np.concatenate([prefix[:k],suffix[k:]]))
                 for suffix in plans] for prefix in plans]
        dump(output,dict(episode=r["episode"],first=[matrix[0][0],matrix[1][1]],cross=matrix,
                         actions=plans.tolist()))
        print(task,seed,i+1,len(starts),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare(sys.argv[2])
    else:
        run(sys.argv[2],int(sys.argv[3]))
