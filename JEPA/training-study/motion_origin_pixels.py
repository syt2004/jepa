"""Test reciprocal motion attribution on original PushT clips with a calibrated visual control."""
import json

import numpy as np
import torch
from torch.func import functional_call

from control_recourse_screen import Model, HERE, coordinates, anchored_score


def train():
    with np.load(HERE/"logged-forks-raw-pusht.npz") as pack:
        z=coordinates(pack["frames"])
        a=torch.from_numpy(pack["actions"])
        ids,dist=pack["groups"],pack["dist"]
    assert len(np.unique(ids))==112
    z[...,4:]*=.12
    z*=4
    xx=a[:64].reshape(-1,10).double()
    yy=(z[:64,:,1:,:2]-z[:64,:,:-1,:2]).reshape(-1,2).double()
    impulse=torch.linalg.lstsq(torch.cat([xx,torch.ones_like(xx[:,:1])],1),yy).solution.float()
    result={"train":ids[:64].tolist(),"cal":ids[64:80].tolist(),"test":ids[80:].tolist(),"arms":{}}
    for seed in (117,941,2027):
        for mode in ("two","origin","stop","end","wrong"):
            torch.manual_seed(seed)
            model=Model(impulse)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            gen=torch.Generator().manual_seed(seed+315)
            count=0
            for _ in range(700):
                group=torch.randint(64,(24,),generator=gen)
                branch=torch.randint(6,(24,),generator=gen)
                other=(branch+torch.randint(1,6,(24,),generator=gen))%6
                t=torch.randint(4,(24,),generator=gen).repeat(2)
                ix=group.repeat(2)
                j=torch.cat((branch,other))
                base=z[ix,j,t]
                true=z[ix,j,t+1]
                target=z[ix,j,t+2]
                act=a[ix,j,t+1]
                mid=model(base,a[ix,j,t])
                p=model(mid,act)
                loss=(mid-true).square().mean()+(p-target).square().mean()
                if mode!="two":
                    fixed={k:v.detach() for k,v in model.named_parameters()}
                    def contrast(state):
                        swapped=base+(state-base).roll(24,0)
                        if mode=="stop":
                            swapped=swapped.detach()
                        s=torch.cat((state,swapped))
                        q=functional_call(model,fixed,(s,act.repeat(2,1)))
                        y=target
                        if mode!="end":
                            q=q-s
                            y=y-true
                        own,alt=(q-y.repeat(2,1)).square().mean(-1).chunk(2)
                        left,right=(alt-own).chunk(2)
                        return (left+right)/2
                    with torch.no_grad():
                        teacher=contrast(true)
                        if mode=="wrong":
                            teacher=teacher.roll(1)
                    value=contrast(mid)
                    count+=int(((teacher>0)&(value<teacher)).sum())
                    aux=((teacher>0)*(teacher-value).clamp_min(0)).mean()
                    grad=torch.autograd.grad(aux,mid,retain_graph=True)[0].detach()
                    ref=(mid.detach()-true)*2/mid.numel()
                    loss=loss+(mid*grad).sum()*(ref.norm()/grad.norm().clamp_min(1e-15))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            stats=anchored_score(model,z,a,dist)
            stats["active"]=count
            result["arms"].setdefault(mode,{})[str(seed)]=stats
            print(seed,mode,flush=True)
    (HERE/"reciprocal-origin-pixels.json").write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    train()
