"""Measure how often random donor pairs reverse order before selecting the extremal pair."""
import numpy as np
import torch

from alias_start import OUT, dump, load
from dual_goal import ROOT, TASKS
from loss import forecast
from prospective import model_for


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    result=[]
    for task in TASKS:
        d=OUT/("dual-"+task)
        with np.load(d/"input.npz") as z:
            p=dict(z)
        with np.load(ROOT/"factual-support"/task/"observations.npz") as z:
            donors=z["actions"]
        plans=np.load(d/"actions.npy")
        rng=np.random.default_rng(562243)
        model=model_for(task,len(p["sd"]))
        a,b=np.triu_indices(16,1)
        for r in load(d/"forecast.json"):
            if "i" not in r:
                continue
            q,i,k=r["q"],r["i"],max(r["direct"])
            ix=rng.choice(len(donors),16,replace=False)
            raw=np.repeat(plans[i,:1],16,axis=0)
            raw[:,k:]=donors[ix,k:]
            idx=[ix.tolist().index(donor) for donor in r["donors"]]
            np.testing.assert_array_equal(raw[idx],plans[i])
            u=torch.tensor((raw-p["mean"])/p["sd"],dtype=torch.float32).reshape(16,5,-1)
            h=torch.from_numpy(p["start"][q]).reshape(1,1,-1)
            z=forecast(model,h.expand(16,-1,-1),u)
            c=(z[None]-torch.from_numpy(p["goals"][q])[:,None]).square().sum(-1).numpy()
            np.testing.assert_allclose(c[:,idx],r["cost"])
            delta=c[:,a].astype(float)-c[:,b]
            reverse=delta[0]*delta[1]<0
            result.append(dict(task=task,episode=r["episode"],pairs=len(a),reverse=int(reverse.sum()),
                               selected_reverse=r["margin"]>0))
    dump(OUT/"dual-coverage.json",result)


if __name__=="__main__":
    main()
