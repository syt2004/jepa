"""Learn local trajectory geometry from native images while retaining the LeWM training loss."""
import json
import sys

import numpy as np
import torch

from channel_reference import prepare
from dropout_credit_pixels import setup
from method_pilot import HERE
from protected_pixels import images,resize,SIGReg
from spatial_current import coordinates,distances,scoring


def shape(x):
    dx=x[:,1:]-x[:,:-1]
    g=dx@dx.transpose(-1,-2)
    energy=g.diagonal(dim1=-2,dim2=-1).sum(-1)
    return g/energy.clamp_min(1e-12)[:,None,None],energy>1e-12


def geometry_bank(x,include_smooth=False):
    result={}
    for mode in (("local","current","scrambled","smooth") if include_smooth else ("local","current","scrambled")):
        bank=[]
        for clip in x.numpy():
            f=torch.from_numpy(coordinates(clip,mode)).float()
            windows=torch.stack([f[t:t+4] for t in range(len(f)-3)])
            g,valid=shape(windows)
            bank.append((g,valid))
        result[mode]=tuple(torch.stack(v) for v in zip(*bank))
    return result


@torch.no_grad()
def assess(m,bank):
    h,pre,options,goal,phys=bank
    def encode(x):
        z=torch.cat([m.encode({"pixels":images(v[:,None])})["emb"][:,0] for v in x.flatten(0,1).split(48)])
        return z.reshape(*x.shape[:2],-1)
    m.eval()
    z,y=encode(h),encode(goal)
    n,k=y.shape[:2]
    mid=m.predict(z,m.action_encoder(pre))[:,-1:]
    ctx=torch.cat((z,mid),1).repeat_interleave(k,0)
    cmd=torch.cat((pre.repeat_interleave(k,0),options.repeat(n,1)[:,None]),1)
    q=m.predict(ctx,m.action_encoder(cmd))[:,-1].reshape_as(y)
    cost=(q.double()[:,:,None]-y.double()[:,None]).square().mean(-1).numpy()
    return {"roll":scoring(cost,phys.numpy()),"observed":scoring(distances(y.numpy()),phys.numpy())}


def joint_relation(planned,seen,want):
    both=torch.cat((planned,seen),1)
    gram=both@both.transpose(1,2)
    energy=gram.diagonal(dim1=-2,dim2=-1).sum(-1)
    return gram/energy.clamp_min(1e-12)[:,None,None],want.repeat(1,2,2)/2


@torch.no_grad()
def motion_scale(m,clips,u):
    m.eval()
    z=m.encode({"pixels":images(clips[:,:4])})["emb"]
    p=m.predict(z[:,:3],m.action_encoder(u[:,:3]))-z[:,:3]
    dx=z[:,1:]-z[:,:-1]
    mag=dx.flatten(1).norm(dim=1)
    use=mag>1e-6
    ratio=p.flatten(1).norm(dim=1)[use]/mag[use]
    return dict(log_absolute=ratio.clamp_min(1e-8).log().abs().tolist(),ratio=ratio.tolist())


def run(task,cross=False,confirm=False,joint=False):
    px,u,ids,held,bank=prepare(task)
    x=resize(px[:64])
    check=resize(px[64:]) if joint else None
    first_bank=bank
    first_ids=held.tolist()
    del px
    target=geometry_bank(x,cross or confirm or joint)
    modes=("self","local","scrambled","smooth","current") if cross else ("ordinary","local","scrambled","current")
    seeds=(2833,4217,6277,8243)
    if confirm or joint:
        from action_frame_coordinates import run as render
        held,first,_,goals,commands,dist=render(task,True,set(ids)|set(held),return_images=True)
        commands=torch.from_numpy(commands)
        torch.testing.assert_close(commands[:,:,0],commands[:,:1,0].expand_as(commands[:,:,0]))
        torch.testing.assert_close(commands[:,:,1],commands[:1,:,1].expand_as(commands[:,:,1]))
        bank=(resize(torch.from_numpy(first)[:,None]),commands[:,0,:1],commands[0,:,1],
              resize(torch.from_numpy(goals)),torch.from_numpy(dist))
        held=np.array(held)
        assert set(ids).isdisjoint(held)
        modes=("ordinary","obs_current","current","smooth","self")
        seeds=(2909,4903,7933)
        if joint:
            modes=("ordinary","current","joint_current","joint_smooth","joint_self")
            seeds=(1931,5113,8011)
    rows={m:[] for m in modes}
    reg=SIGReg(num_proj=128)
    for seed in seeds:
        for mode in modes:
            torch.manual_seed(seed)
            m=setup(u.shape[-1]).train()
            opt=torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            rng=torch.Generator().manual_seed(seed+17)
            for j in range(48):
                ix=torch.randperm(len(x),generator=rng)[:16]
                t=torch.randint(x.shape[1]-3,(16,),generator=rng)
                times=t[:,None]+torch.arange(4)
                torch.manual_seed(seed*257+j)
                z=m.encode({"pixels":images(x[ix[:,None],times])})["emb"]
                pred=m.predict(z[:,:3],m.action_encoder(u[ix[:,None],times[:,:3]]))
                risk=(pred-z[:,1:]).square().mean()+.09*reg(z.transpose(0,1))
                if mode!="ordinary":
                    g,_=shape(z)
                    kind=mode.removeprefix("joint_")
                    target_kind={"self":"local","obs_current":"current"}.get(kind,kind)
                    target_g,valid=target[target_kind]
                    ok=valid[ix,t]
                    want=g.detach() if kind=="self" else target_g[ix,t]
                    if (cross or confirm or joint) and mode!="obs_current":
                        seen=z[:,1:]-z[:,:-1]
                        planned=pred-z[:,:-1]
                        if mode.startswith("joint_"):
                            g,want=joint_relation(planned,seen,want)
                        else:
                            scale=seen.flatten(1).norm(dim=1)*planned.flatten(1).norm(dim=1)
                            g=(planned@seen.transpose(1,2))/scale.clamp_min(1e-12)[:,None,None]
                    diff=(g-want).square().sum((1,2))
                    risk=risk+(diff*ok).sum()/ok.sum().clamp_min(1)
                opt.zero_grad()
                risk.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            result=assess(m,bank)
            if joint:
                result={"independent":result,"initial":assess(m,first_bank),
                        "motion":motion_scale(m,check,u[64:])}
            rows[mode].append(result)
        print(task,seed,flush=True)
    out=dict(train=ids[:64].tolist(),held=held.tolist(),seeds=seeds,steps=48,rows=rows)
    if joint:
        out["first_ids"]=first_ids
        out["scale_check_ids"]=ids[64:].tolist()
    stem="spatial-current-joint" if joint else "spatial-current-confirm" if confirm else "spatial-current-cross" if cross else "spatial-current-train"
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in (s for s in sys.argv[1:] if not s.startswith("--")):
        run(task,"--cross" in sys.argv,"--confirm" in sys.argv,"--joint" in sys.argv)
