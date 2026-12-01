"""Check whether the actual goal adds choice information over marginalizing unrelated goals."""
import sys
import numpy as np
import torch
from alias_start import OUT,dump,hash_file,load
from loss import forecast
from optimizer_memory import ROOT
from prospective import model_for
from suffix_repeat import SEEDS
from suffix_repeat_report import TASKS
from suffix_search import study
from path_margin_report import weights,describe


@torch.inference_mode()
def control(task,fresh):
    torch.set_num_threads(1)
    d=OUT/(("repeat-" if fresh else "suffix-")+task)
    original=load(d/"forecast.json")
    rows=[r for r in original if "index" in r]
    starts=np.load(d/"starts.npy")
    model=model_for(task,starts.shape[-1])
    if fresh:
        with np.load(d/"input.npz") as z:
            fixed=dict(z)
    else:
        cohorts=study(task)
    with np.load(ROOT/"factual-support"/task/"observations.npz") as z:
        controls=z["goal"].reshape(len(z["eps"]),-1)
    output=[]
    for r in rows:
        i,q=r["index"],r["q"]
        p=fixed if fresh else cohorts[r["batch"]][1]
        u=torch.tensor((starts[i]-p["mean"])/p["sd"],dtype=torch.float32).reshape(2,5,-1)
        h=torch.from_numpy(p["start"][q]).reshape(1,1,-1).expand(2,1,-1)
        pred=forecast(model,h,u).numpy()
        actual=np.square(pred-p["goal"][q].reshape(1,-1)).sum(-1)
        np.testing.assert_allclose(actual,r["cost" if fresh else "costs"],rtol=1e-4,atol=1e-4)
        average=np.square(pred[:,None,:].astype(float)-controls[None]).sum(-1).mean(-1)
        output.append(dict(index=i,episode=r["episode"],reference=average.tolist(),actual=actual.tolist()))
    dest=d/"marginal-goal.json"
    dump(dest,output)
    (d/"marginal-goal.sha256").write_text(hash_file(dest))


def report(fresh):
    items=[]
    for task in TASKS:
        d=OUT/(("repeat-" if fresh else "suffix-")+task)
        assert hash_file(d/"marginal-goal.json")==(d/"marginal-goal.sha256").read_text()
        for r in load(d/"marginal-goal.json"):
            i=r["index"]
            files=[d/f"search-{s}-{i}.json" for s in SEEDS] if fresh else [d/f"search-{i}.json"]
            runs=[load(f) for f in files]
            assert all(o["episode"]==r["episode"] for o in runs)
            dprob=np.mean([int(o["first"][0]>0)-int(o["first"][1]>0) for o in runs])
            votes=[np.sign(r[k][1]-r[k][0]) for k in ("actual","reference")]
            items.append(dict(task=task,group=r["episode"]//101 if task=="pusht" else r["episode"],
                              actual=votes[0]*dprob/2,reference=votes[1]*dprob/2,different=votes[0]!=votes[1]))
    w=weights(items)
    w/=w.sum(1,keepdims=True)
    actual=np.array([r["actual"] for r in items])
    reference=np.array([r["reference"] for r in items])
    dump(OUT/("goal-replication.json" if fresh else "goal-discovery.json"),
         dict(n=len(items),changed=sum(bool(r["different"]) for r in items),own=describe(w@actual),
              marginal=describe(w@reference),own_minus_marginal=describe(w@(actual-reference))))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report(sys.argv[2]=="fresh")
    else:
        control(sys.argv[1],sys.argv[2]=="fresh")
