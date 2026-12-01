"""Locate the first CEM step at which previously identical executable prefixes diverge."""
import sys
import numpy as np
import torch

from alias_start import OUT, dump, hash_file, load
from gradient_conflict import first
from loss import forecast
from physics import environment
from prospective import model_for
from suffix_search import study


@torch.inference_mode()
def run(task):
    torch.set_num_threads(1)
    dest=OUT/("suffix-"+task)
    assert all(hash_file(dest/k)==v for k,v in load(dest/"seal.json").items())
    starts=np.load(dest/"starts.npy")
    model=model_for(task,starts.shape[-1])
    cohorts=study(task)
    env,push=environment(task)
    records=[]
    for r in load(dest/"forecast.json"):
        i,q,k=r["index"],r["q"],r["k"]
        _,p,pairs,actions=cohorts[r["batch"]]
        orig=actions[next(j for j,s in enumerate(pairs) if s["episode"]==r["episode"]),0]
        base=torch.tensor((starts[i]-p["mean"])/p["sd"],dtype=torch.float32).reshape(2,5,-1)
        generator=torch.Generator().manual_seed(450977+i)
        noise=torch.randn((300,5,base.shape[-1]),generator=generator)
        noise[0]=0.
        candidates=base[:,None]+noise[None]
        raw=candidates.numpy().reshape(2,300,25,-1)*p["sd"]+p["mean"]
        np.testing.assert_equal(raw[0,:,:k],raw[1,:,:k])
        prefix_ok=np.array([first(task,env,push,p,q,a[:k])>0 for a in raw[0]])
        h=torch.from_numpy(p["start"][q]).reshape(1,1,-1).expand(300,1,-1)
        goal=torch.from_numpy(p["goal"][q]).reshape(1,-1)
        elites,means=[],[]
        for u in candidates:
            cost=(forecast(model,h,u)-goal).square().sum(-1)
            ids=cost.topk(30,largest=False).indices
            elites.append(ids.numpy())
            means.append(u[ids].mean(0).numpy().reshape(25,-1)*p["sd"]+p["mean"])
        with_orig=[np.concatenate([a[:k],orig[k:]]) for a in means]
        records.append(dict(q=q,episode=r["episode"],k=k,common=int(len(np.intersect1d(*elites))),
                            prefix_rms=float(np.mean(((means[0][:k]-means[1][:k])/p["sd"])**2)**.5),
                            successful_prefixes=int(prefix_ok.sum()),elite_prefix_hits=[int(prefix_ok[e].sum()) for e in elites],
                            mean_prefix=[first(task,env,push,p,q,a[:k]) for a in means],
                            same_tail=[first(task,env,push,p,q,a) for a in with_orig]))
    dump(dest/"elite-prefix.json",records)


if __name__=="__main__":
    run(sys.argv[1])
