"""Append learned path coordinates to LeWM. Keep the goal code fixed across dynamics controls."""
import json
import sys

import numpy as np
import torch

from action_potential import predict as rollout
from integrable_controls import controls, system
from log_displacement import views
from method_pilot import HERE,ROOT,model_for,panel
from motion_train import choose
from visual_potential import stepfit
from witness_switch import pair_metrics


def forecasts(m,sets,plan,off):
    cases={}
    for tag,(ids,h,prev,a,y,d) in sets.items():
        n,k=a.shape[:2]
        raw=torch.cat([prev[:,None].expand(-1,k,-1,-1),a[:,:,None]],2)
        with torch.no_grad():
            q=rollout(m,h[:,:2].repeat_interleave(k,0),raw.flatten(0,1),off)[:,-1].reshape_as(y)
        # The second observed frame is the origin, so the first prefix action is history.
        cases[tag]=(ids,h[:,1],controls(raw[:,:,1:],off),q,y,d)
    h,y,raw,ids,ok,dist=plan
    n,k=raw.shape[:2]
    with torch.no_grad():
        q=rollout(m,h.repeat_interleave(k,0),raw.flatten(0,1),off)[:,-1].reshape(n,k,-1)
    cases["plan"]=(ids,h[:,0],controls(raw,off),q,y,(ok,dist))
    return cases


def run(task):
    blocks=[panel(task,ROOT/v/task/"observations.npz") for v in ("prospective","timing","replication")]
    z,u=(torch.cat([v[k] for v in blocks]) for k in (0,1))
    ids=np.concatenate([v[2] for v in blocks])
    sets,plan=views(task,ids)
    m=model_for(task,u.shape[-1]//5)
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        off=torch.tensor(f["mean"]/f["sd"]).double()
    cases=forecasts(m,sets,plan,off)
    out={"test":{tag:c[0] for tag,c in cases.items()},"seeds":{}}
    for seed in (117,941,2027):
        fit=torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))[:80]
        row={"fit":ids[fit].tolist(),"arms":{}}
        for label in ("integrable","unrestricted","wrong"):
            state,motor,boundary,_=system(z[fit],u[fit],off,label)
            coords=z[fit].double()@state
            mean=coords.mean((0,1))
            sd=coords.std((0,1)).clamp_min(1e-8)
            xc=(coords-mean)/sd
            weight=(z[fit,1:]-z[fit,:-1]).double().square().sum()/((xc[:,1:]-xc[:,:-1]).square().sum().clamp_min(1e-12))
            learned=stepfit(xc,controls(u[fit],off),seed)
            with torch.no_grad():
                stats={}
                for tag,(_,origin,a,q,y,d) in cases.items():
                    y=y.double()
                    op=origin.double()
                    v0=(op@state-mean)/sd
                    goal=(y@state-mean)/sd
                    code=v0[:,None]+(a.sum(2)@motor-(op@boundary)[:,None])/sd
                    ordinary=v0[:,None].expand(-1,a.shape[1],-1)
                    for step in a.unbind(2):
                        ordinary=learned(ordinary,step)
                    projected=(q.double()@state-mean)/sd
                    base=(q.double()[:,:,None]-y[:,None]).square().sum(-1)
                    rr={}
                    for mode,pr in (("native",None),("projected",projected),("ordinary",ordinary),
                                    ("sum",code),("wrong_plan",code.roll(1,1))):
                        cost=base if pr is None else base+weight*(pr[:,:,None]-goal[:,None]).square().sum(-1)
                        if tag=="plan":
                            c=cost[:,:,0].numpy()
                            rr[mode]={"distance":choose(c,d[1])[0].tolist(),"success":choose(c,d[0])[0].tolist()}
                        else:
                            rr[mode]=pair_metrics(cost.numpy(),d)
                    stats[tag]=rr
                row["arms"][label]=stats
        out["seeds"][str(seed)]=row
        (HERE/f"potential-jepa-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
