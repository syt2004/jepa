"""Transplant the other successful initialization's CEM edit at fixed control-space norm."""
import json
import sys

import numpy as np
import torch

from loss import forecast
from physics import environment
from plan_probability import check_plan
from prospective import HERE,model_for
from task_units import load


def read(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def run(study,task):
    old=study=="factual-support"
    names=("original","reversed" if old else "alternative")
    dates=(910231,181964,742191) if old else (713413,824953)
    root=HERE/study/task
    pack=load(root) if old else dict(np.load(root/"test.npz"))
    folders=[root/arm for arm in names]
    initial=[load(p) for p in folders]
    scores=[read(p/"scores.json") for p in folders]
    qs=[r["q"] for r in scores[1]]
    choose=[np.array([{r["q"]:i for i,r in enumerate(rows)}[q] for q in qs]) for rows in scores]
    normalized=[]
    mean,sd=pack["mean"],pack["sd"]
    for data,idx in zip(initial,choose,strict=True):
        np.testing.assert_equal(data["eps"][idx],pack["eps"][qs])
        normalized.append((data["actions"][idx]-mean)/sd)
    torch.set_num_threads(1)
    model=model_for(task,len(sd))
    env,push=environment(task)
    records=[]
    for seed in dates:
        actual,costs=[],[]
        for side,(p,idx) in enumerate(zip(folders,choose,strict=True)):
            src,positions=p,idx
            if old and seed==181964 and side==0:
                src,positions=root,qs
            stem="cem" if (old and seed==910231) or (src==root) else f"seed-{seed}"
            raw=np.load(src/(stem+"-actions.npy"))[positions]
            costs.append(np.array([r["final"] for r in read(src/(stem+".json"))])[positions])
            actual.append((raw-mean)/sd)
        changes=[a-i for a,i in zip(actual,normalized,strict=True)]
        lengths=[np.sqrt(np.mean(d**2,axis=(1,2))) for d in changes]
        assert all(np.all(r>0) for r in lengths)
        if old:
            file="pair-results.json" if seed==910231 else f"pair-seed-{seed}.json"
            paired=read(root/file)
            known=[{r[arm]["q"]:(r[arm]["success"],r[arm]["error"]) for r in paired} for arm in names]
        else:
            paired=read(root/f"physical-{seed}.json")
            known=[{r["q"]:(not r["failed"],r["error"]) for r in paired[arm]} for arm in names]
        for arm in range(2):
            other=1-arm
            rel=lengths[arm]/lengths[other]
            transferred=normalized[arm]+rel[:,None,None]*changes[other]
            np.testing.assert_allclose(((transferred-normalized[arm])**2).mean((1,2)),lengths[arm]**2)
            controls=np.concatenate([actual[arm],transferred])
            h=torch.from_numpy(np.tile(pack["start"][qs].reshape(len(qs),1,-1),(2,1,1)))
            u=torch.tensor(controls,dtype=torch.float32).reshape(2*len(qs),5,-1)
            predicted=forecast(model,h,u).numpy().reshape(2,len(qs),-1)
            c=((predicted-pack["goal"][qs].reshape(1,len(qs),-1))**2).sum(-1)
            np.testing.assert_allclose(c[0],costs[arm],atol=5e-4,rtol=3e-5)
            for j,q in enumerate(qs):
                success,error=known[arm][q]
                transferred_ok,transferred_error=check_plan(task,env,push,pack,q,transferred[j]*sd+mean)
                records.append(dict(q=q,episode=int(pack["eps"][q]),seed=seed,arm=names[arm],
                                    own_cost=float(c[0,j]),swapped_cost=float(c[1,j]),
                                    own_success=success,swapped_success=transferred_ok,
                                    own_error=error,swapped_error=transferred_error))
    (root/"swap-corrections.json").write_text(json.dumps(records,indent=2,allow_nan=False))
    print(study,task,len(records),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
