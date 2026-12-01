"""Read both scoring conventions on newly optimized plans, with paired physical distances."""
import sys
import numpy as np
import torch

from action_bounds import OUT,dump,read
from loss import forecast
from path_margin import delta,errors,replay_path
from physics import environment
from prospective import model_for
from task_units import FIELD,native


@torch.inference_mode()
def run(task):
    torch.set_num_threads(1)
    f = OUT/task
    rows = [r for r in read(f/"forecast.json") if "index" in r]
    with np.load(f/"fresh.npz") as z:
        pack = dict(z)
    init = np.load(f/"initial.npy")
    model = model_for(task,len(pack["sd"]))
    env,push = environment(task)
    table = []
    for r in rows:
        q = r["q"]
        p = [read(f/f"search-{v}-{q}.json") for v in ("raw","projected")]
        a = np.stack([init[r["index"]],*[o["actions"] for o in p]])
        assert np.all(np.abs(a[0])<=1)
        all_a = np.stack([a,np.clip(a,-1,1)])
        u = torch.tensor((all_a-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(12,5,-1)
        h = torch.from_numpy(pack["start"][q]).reshape(1,1,-1).expand(len(u),1,-1)
        cost = (forecast(model,h,u)-torch.from_numpy(pack["goal"][q]).reshape(1,-1)).square().sum(-1).reshape(2,3,2).numpy()
        g = native(task,pack[FIELD[task]][2*q+1])
        distances = np.array([[errors(task,delta(task,replay_path(task,env,push,pack,q,v),g)) for v in pair] for pair in a])
        table.append(dict(q=q,episode=r["episode"],group=r["episode"],task=task,cost=cost.tolist(),
                          physical_best=distances.min(-1).tolist(),physical_end=distances[:,:,-1].tolist()))
    dump(OUT/f"{task}-fresh-cost.json",table)


if __name__=="__main__":
    run(sys.argv[1])
