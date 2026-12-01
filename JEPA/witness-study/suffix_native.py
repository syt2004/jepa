"""Evaluate the same excluded suffixes with actual dynamics and a terminal-only objective."""
import sys
import numpy as np
from alias_start import OUT, dump, load
from gradient_conflict import first
from optimizer_memory import ROOT
from path_margin import replay_path
from physics import environment
from task_units import FIELD, error_units, native


def run(task,only_failed=False):
    folder=ROOT/"factual-support"/task
    with np.load(folder/"observations.npz") as z:
        p=dict(z)
    final=np.load(folder/"cem-actions.npy")
    env,push=environment(task)
    results=[]
    for r in load(OUT/f"{task}-suffix.json"):
        if only_failed and r["search_hit"]:
            continue
        q,k=r["q"],r["hit"]
        a=np.repeat(p["actions"][q:q+1],8,axis=0)
        a[1:,k:]=p["actions"][r["donors"],k:]
        moves=np.concatenate([a,final[q:q+1]])
        hits=[first(task,env,push,p,q,u) for u in moves]
        assert hits==[k]*8+[r["search_hit"]]
        path=np.stack([replay_path(task,env,push,p,q,u) for u in moves])
        goal=native(task,p[FIELD[task]][2*q+1])
        errors=error_units(task,path,goal)
        scores={}
        for key,cost in (("terminal",errors[:,-1]),("checkpoints",errors[:,4::5].min(1)),("minimum",errors.min(1))):
            tol=1e-4*max(1.,max(cost))
            rank=np.where(abs(cost[:8]-cost[-1])<=tol,.5,(cost[:8]<cost[-1]).astype(float))
            scores[key]=dict(spread=bool(np.ptp(cost[:8])>tol),rank=rank.tolist(),
                             cross=bool(min(rank)==0 and max(rank)==1),costs=cost.tolist())
        results.append(dict(q=q,episode=r["episode"],changed=r["different"],hit=k,
                            search_hit=r["search_hit"],scores=scores))
    dest=OUT/f"{task}-native-failed.json" if only_failed else OUT/f"{task}-native.json"
    if dest.exists():
        for old,new in zip(load(dest),results,strict=True):
            for name in old["scores"]:
                np.testing.assert_allclose(old["scores"][name]["costs"],new["scores"][name]["costs"],atol=1e-6,rtol=1e-6)
    dump(dest,results)
    print(task,len(results),"native comparisons",flush=True)


if __name__=="__main__":
    run(sys.argv[1],"--failed" in sys.argv)
