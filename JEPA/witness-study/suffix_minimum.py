"""Compare the terminal score to a training-free minimum over predicted checkpoints."""
import sys
import numpy as np
import torch

from alias_start import OUT, dump, load
from optimizer_memory import ROOT
from physical_risk import trajectory
from prospective import model_for


@torch.inference_mode()
def run(task, aligned=False):
    torch.set_num_threads(1)
    folder=ROOT/"factual-support"/task
    with np.load(folder/"observations.npz") as z:
        p=dict(z)
    final=np.load(folder/"cem-actions.npy")
    model=model_for(task,len(p["sd"]))
    rows=[]
    for r in load(OUT/f"{task}-suffix.json"):
        q,k=r["q"],r["hit"]
        if aligned:
            k=5*((k+4)//5)
        a=np.repeat(p["actions"][q:q+1],8,axis=0)
        a[1:,k:]=p["actions"][r["donors"],k:]
        raw=np.concatenate([a,final[q:q+1]])
        h=torch.from_numpy(p["start"][q]).reshape(1,1,-1).expand(9,1,-1)
        u=torch.tensor((raw-p["mean"])/p["sd"],dtype=torch.float32).reshape(9,5,-1)
        cost=(trajectory(model,h,u)-torch.from_numpy(p["goal"][q]).reshape(1,1,-1)).square().sum(-1).numpy()
        if aligned:
            ref=np.broadcast_to(cost[:1,:k//5],cost[:8,:k//5].shape)
            np.testing.assert_allclose(cost[:8,:k//5],ref,rtol=1e-5,atol=1e-4)
        else:
            np.testing.assert_allclose(cost[:,-1],r["costs"],rtol=1e-4,atol=1e-4)
        v={}
        for key,c in (("terminal",cost[:,-1]),("minimum",cost.min(1))):
            tol=1e-4*max(1.,max(c))
            rank=np.where(abs(c[:8]-c[-1])<=tol,.5,(c[:8]<c[-1]).astype(float))
            v[key]=dict(variance=float(np.var(c[:8])),spread=bool(np.ptp(c[:8])>tol),
                        rank=rank.tolist(),reversal=bool(min(rank)==0 and max(rank)==1))
        rows.append(dict(q=q,episode=r["episode"],task=task,group=r["episode"]//101 if task=="pusht" else r["episode"],
                         changed=bool(np.any(a!=a[0])),failed=(r["search_hit"]==0),metrics=v))
    tag="aligned" if aligned else "minimum"
    dump(OUT/f"{task}-{tag}.json",rows)


if __name__=="__main__":
    run(sys.argv[1],"--aligned" in sys.argv)
