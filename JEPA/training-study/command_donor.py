"""Use one separate labeled branch to forecast an unseen branch at the same start."""
import json
import sys
import numpy as np
import torch

from action_units import chart,weights
from method_pilot import HERE,model_for
from protected_response import physical,predict
from signed_command_memory import bounded
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    ids,h,prefix,branch,z,following,y,dist=physical(task,set())
    n,k,d=z.shape
    h=h.repeat_interleave(k,0)
    a=torch.cat((prefix.repeat_interleave(k,0),branch.reshape(n*k,1,-1)),1)
    nxt=torch.cat((a[:,1:],following.repeat_interleave(k,0)),1)
    m=model_for(task,branch.shape[-1]//5).eval().requires_grad_(False)
    p=predict(m,h,a)
    left,sv,axis=chart(m,h,a)
    inv,_=weights(sv)
    def invert(err):
        c=(axis@err.unsqueeze(-1)).squeeze(-1)
        return bounded((left@((inv*c).unsqueeze(-1))).squeeze(-1))
    err=z-p.reshape(n,k,d)
    delta=invert(err.flatten(0,1)).reshape(n,k,-1)
    def forecast(v):
        u=a.clone()
        u[:,-1]+=v.flatten(0,1)
        mid=predict(m,h,u)
        pred=predict(m,torch.cat((h[:,1:],mid[:,None]),1),nxt).reshape(n,k,d)
        return (pred.double()[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
    raw=forecast(torch.zeros_like(delta))
    own=forecast(delta)
    tally={}
    for donor in range(k):
        keep=[j for j in range(k) if j!=donor]
        v=delta[:,donor:donor+1].expand_as(delta)
        latent=err[:,donor:donor+1].expand_as(err).flatten(0,1)
        conditions=dict(raw=raw,own=own,same=forecast(v),wrong=forecast(v.roll(1,0)),
                        same_latent=forecast(invert(latent).reshape_as(v)))
        for name,cost in conditions.items():
            score=pair_metrics(cost[:,keep][:,:,keep],dist[:,keep][:,:,keep])
            row=tally.setdefault(name,{'correct':np.zeros(n),'trials':np.zeros(n)})
            for key in row:
                row[key]+=score[key]
    out=dict(test=ids,arms={k:{s:v.tolist() for s,v in r.items()} for k,r in tally.items()})
    (HERE/f'command-donor-{task}.json').write_text(json.dumps(out,allow_nan=False),encoding='utf8')
    print(task,'donor',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(sys.argv[1])
