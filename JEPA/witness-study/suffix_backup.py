"""Test the unoptimized tails as backups after each actual optimized prefix."""
import sys
import numpy as np
from alias_start import OUT, dump, load
from gradient_conflict import first
from path_margin_report import describe, weights
from physics import environment
from suffix_repeat import SEEDS
from suffix_search import study


def evaluate(task,fresh):
    dest=OUT/(("repeat-" if fresh else "suffix-")+task)
    if fresh:
        with np.load(dest/"input.npz") as z:
            fixed=dict(z)
    else:
        cohorts=study(task)
    starts=np.load(dest/"starts.npy")
    env,push=environment(task)
    rows=[]
    for r in load(dest/"forecast.json"):
        if "index" not in r:
            continue
        i,q,k=r["index"],r["q"],r["k"]
        p=fixed if fresh else cohorts[r["batch"]][1]
        cost=r["cost" if fresh else "costs"]
        inputs=[dest/f"search-{s}-{i}.json" for s in SEEDS] if fresh else [dest/f"search-{i}.json"]
        matrices=[]
        for fn in inputs:
            plans=np.asarray(load(fn)["actions"])
            m=[[first(task,env,push,p,q,np.concatenate([prefix[:k],tail[k:]])) for tail in starts[i]] for prefix in plans]
            matrices.append(m)
        rows.append(dict(task=task,group=r["group"],episode=r["episode"],k=k,cost=cost,matrices=matrices))
    dump(dest/"unchanged-tails.json",rows)


def report(fresh):
    rows=[]
    for t in ("tworooms","reacher","pusht","cube"):
        rows+=load(OUT/(("repeat-" if fresh else "suffix-")+t)/"unchanged-tails.json")
    result={}
    for t in ("all","tworooms","reacher","pusht","cube"):
        x=[r for r in rows if t=="all" or r["task"]==t]
        w=weights(x)
        w/=w.sum(1,keepdims=True)
        mat=np.array([r["matrices"] for r in x])
        k=np.array([r["k"] for r in x])[:,None,None,None]
        early=(mat>0)&(mat<=k)
        np.testing.assert_equal(early[:,:,:,0],early[:,:,:,1])
        d=(mat[:,:,:,0]>0).astype(float)-(mat[:,:,:,1]>0)
        vote=np.sign([r["cost"][1]-r["cost"][0] for r in x])
        result[t]=dict(prefixes=int(early[:,:,:,0].size),prefix_failed=int((~early[:,:,:,0]).sum()),
                       discordant=int(abs(d).sum()),correct=float(((abs(d)+vote[:,None,None]*d)/2).sum()),
                       advantage_over_random=describe(w@(d.mean((1,2))*vote/2)))
    dump(OUT/("backup-replication.json" if fresh else "backup-discovery.json"),result)


if __name__=="__main__":
    fresh=sys.argv[2]=="fresh"
    if sys.argv[1]=="report":
        report(fresh)
    else:
        evaluate(sys.argv[1],fresh)
