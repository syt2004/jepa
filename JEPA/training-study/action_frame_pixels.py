"""Screen rotation-only supervision on PushT with an independent non-floor physical control."""
import json
import numpy as np
import torch
from torch.func import functional_call
from action_frame_train import contrasts,target
from control_recourse_screen import Model,HERE,coordinates,anchored_score


def run():
    with np.load(HERE/"logged-forks-raw-pusht.npz") as d:
        z=coordinates(d["frames"])
        a=torch.from_numpy(d["actions"])
        ids,dist=d["groups"],d["dist"]
    z[...,4:]*=.12
    z*=4
    x=a[:64].reshape(-1,10).double()
    y=(z[:64,:,1:,:2]-z[:64,:,:-1,:2]).reshape(-1,2).double()
    impulse=torch.linalg.lstsq(torch.cat([x,torch.ones_like(x[:,:1])],1),y).solution.float()
    out={"train":ids[:64].tolist(),"cal":ids[64:80].tolist(),"test":ids[80:].tolist(),"arms":{}}
    for seed in (117,941,2027):
        for mode in ("two","orientation","shape","all","wrong"):
            torch.manual_seed(seed)
            model=Model(impulse)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            rng=torch.Generator().manual_seed(seed+315)
            valid=0
            for _ in range(700):
                group=torch.randint(64,(24,),generator=rng)
                branch=torch.randint(6,(24,),generator=rng)
                other=(branch+torch.randint(1,6,(24,),generator=rng))%6
                t=torch.randint(4,(24,),generator=rng).repeat(2)
                i=group.repeat(2)
                j=torch.cat([branch,other])
                ctx=z[i,j,t]
                true=z[i,j,t+1]
                cmd=a[i,j,t+1]
                mid=model(ctx,a[i,j,t])
                loss=(mid-true).square().mean()+(model(mid,cmd)-z[i,j,t+2]).square().mean()
                if mode!="two":
                    menu=torch.stack([cmd.roll(k,0) for k in (0,3,11,19)],1)
                    fixed={k:v.detach() for k,v in model.named_parameters()}
                    def query(h):
                        return contrasts(functional_call(model,fixed,(h[:,None].expand(-1,4,-1),menu)))
                    p=query(mid)
                    with torch.no_grad():
                        tgt,keep=target(p,query(true),mode)
                    valid+=int(keep.sum())
                    aux=((p-tgt).square().mean((1,2))*keep).mean()
                    g=torch.autograd.grad(aux,mid,retain_graph=True)[0].detach()
                    ref=2*(mid.detach()-true)/mid.numel()
                    loss=loss+(mid*g).sum()*(ref.norm()/g.norm().clamp_min(1e-15))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            stats=anchored_score(model,z,a,dist)
            stats["valid"]=valid
            out["arms"].setdefault(mode,{})[str(seed)]=stats
            print(seed,mode,flush=True)
        (HERE/"frame-pixels.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
