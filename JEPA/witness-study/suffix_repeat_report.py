"""Audit the sealed low-cost rule and split its actual outcome into prefix and suffix effects."""
import sys
import numpy as np
from alias_start import OUT,dump,hash_file,load
from gradient_conflict import first
from path_margin_report import describe,weights
from physics import environment
from suffix_repeat import SEEDS
from suffix_search import study

TASKS=("tworooms","reacher","pusht","cube")


def cross_original(task):
    d=OUT/("suffix-"+task)
    rows=load(d/"forecast.json")
    env,push=environment(task)
    cohorts=study(task)
    results=[]
    for r in rows:
        i,q,k=r["index"],r["q"],r["k"]
        saved=load(d/f"search-{i}.json")
        a=np.array(saved["actions"])
        p=cohorts[r["batch"]][1]
        mat=[[first(task,env,push,p,q,np.concatenate([x[:k],y[k:]])) for y in a] for x in a]
        assert [mat[0][0],mat[1][1]]==saved["first"]
        results.append(dict(episode=r["episode"],group=r["group"],task=task,k=k,cost=r["costs"],matrix=[mat]))
    dump(d/"cross.json",results)


def summarize(rows):
    w=weights(rows)
    wn=w/w.sum(1,keepdims=True)
    cost=np.array([r["cost"] for r in rows])
    v=np.sign(cost[:,1]-cost[:,0])
    times=np.array([r["matrix"] for r in rows])
    y=(times>0).astype(float)
    aa,ab,ba,bb=y[:,:,0,0],y[:,:,0,1],y[:,:,1,0],y[:,:,1,1]
    delta=aa-bb
    prefix=(aa-ba+ab-bb)/2
    suffix=(aa-ab+ba-bb)/2
    np.testing.assert_equal(prefix+suffix,delta)
    gain=wn@(v*delta.mean(1)/2)
    borrowed=np.zeros(len(w))
    valid=np.ones(len(w),bool)
    for i,r in enumerate(rows):
        ix=[j for j,s in enumerate(rows) if s["task"]==r["task"] and s["group"]!=r["group"]]
        mass=w[:,ix].sum(1)
        valid &= (mass>0)|(w[:,i]==0)
        vote=np.divide(w[:,ix]@v[ix],mass,where=mass>0,out=np.zeros_like(mass))
        borrowed+=wn[:,i]*vote*delta[i].mean()/2
    contrast=gain-borrowed
    contrast[~valid]=np.nan
    limits=np.array([r["k"] for r in rows])[:,None,None,None]
    early=(times>0)&(times<=limits)
    np.testing.assert_equal(early[:,:,:,0],early[:,:,:,1])
    return dict(n=len(rows),discordant=abs(delta).sum(0).astype(int).tolist(),
                correct=((np.abs(delta)+v[:,None]*delta)/2).sum(0).tolist(),ties=int((v==0).sum()),
                safety=describe(gain+wn@((aa+bb)/2).mean(1)),random=describe(wn@((aa+bb)/2).mean(1)),
                gain=describe(gain),own_over_borrowed=describe(contrast),
                prefix_gain=describe(wn@(v*prefix.mean(1)/2)),suffix_gain=describe(wn@(v*suffix.mean(1)/2)),
                before_original_hit_gain=describe(wn@(v*(early[:,:,0,0].astype(float)-early[:,:,1,1]).mean(1)/2)),
                agreements=int(np.sum(delta[:,0]*delta[:,-1]>0)) if delta.shape[1]>1 else None,
                reversals=int(np.sum(delta[:,0]*delta[:,-1]<0)) if delta.shape[1]>1 else None)


def report(fresh):
    rows=[]
    for task in TASKS:
        if not fresh:
            rows.extend(load(OUT/("suffix-"+task)/"cross.json"))
            continue
        d=OUT/("repeat-"+task)
        assert all(hash_file(d/k)==v for k,v in load(d/"seal.json").items())
        for r in load(d/"forecast.json"):
            if "index" in r:
                s=[load(d/f'search-{seed}-{r["index"]}.json') for seed in SEEDS]
                assert all(o["episode"]==r["episode"] for o in s)
                rows.append(dict(**r,task=task,matrix=[o["cross"] for o in s]))
    result={t:summarize([r for r in rows if t=="all" or r["task"]==t]) for t in (*TASKS,"all")}
    dump(OUT/("replication.json" if fresh else "discovery-cross.json"),result)


if __name__=="__main__":
    if sys.argv[1]=="cross":
        cross_original(sys.argv[2])
    else:
        report(sys.argv[1]=="fresh")
