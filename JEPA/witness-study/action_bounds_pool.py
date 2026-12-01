"""Isolate the scoring effect while holding every first-round CEM candidate fixed."""
import sys
import numpy as np
import torch

from action_bounds import NAT,OUT,dump,rows_for
from gradient_conflict import first
from loss import forecast
from physics import environment
from prospective import model_for


@torch.inference_mode()
def run(task):
    torch.set_num_threads(1)
    env,push = environment(task)
    pack,rows = rows_for(task,NAT)
    model = model_for(task,len(pack["sd"]))
    lo,hi = [torch.tensor((v-pack["mean"])/pack["sd"],dtype=torch.float32).repeat(5) for v in (-1,1)]
    records = []
    for r in rows:
        q = r["q"]
        a = r["raw"][0]
        center = torch.tensor((a-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(5,-1)
        noise = torch.randn((300,*center.shape),generator=torch.Generator().manual_seed(934931+q))
        u = center+noise
        u[0] = center
        h = torch.from_numpy(r["h"]).reshape(1,1,-1).expand(300,1,-1)
        g = torch.from_numpy(r["g"]).reshape(1,-1)
        costs = [(forecast(model,h,v)-g).square().sum(-1) for v in (u,u.clamp(min=lo,max=hi))]
        ix = [c.topk(30,largest=False).indices for c in costs]
        hits = []
        chosen = [u[k].mean(0) for k in ix]+[u[k[0]] for k in ix]+[u[0],u[1]]
        for v in chosen:
            raw = v.numpy().reshape(a.shape)*pack["sd"]+pack["mean"]
            hits.append(first(task,env,push,pack,q,raw))
        records.append(dict(task=task,q=q,episode=r["episode"],group=r["group"],first=hits,
                            elite_overlap=len(set(ix[0].tolist())&set(ix[1].tolist())),
                            same_best=int(ix[0][0])==int(ix[1][0]),best=[int(i[0]) for i in ix]))
    dump(OUT/f"{task}-pool.json",records)
    print(task,len(records),flush=True)


if __name__=="__main__":
    run(sys.argv[1])
