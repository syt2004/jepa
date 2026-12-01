"""Does a generated middle state preserve which recent motion explains the next observed change?"""
import copy
import json
import sys

import numpy as np
import torch

from log_displacement import test, views
from lost_partial_goal import terminal
from method_pilot import HERE, panel
from trace_offset import assemble


def donor_indices(z, ids):
    # Use similar previous poses, chosen without reading the next frame or command.
    dist = torch.cdist(z[:, 1], z[:, 1])
    dist.masked_fill_(torch.from_numpy(ids[:, None] == ids[None, :]), float("inf"))
    return dist.argmin(1)


def motion_gap(m, h, cmd, mid, wrong, increment=True):
    b = len(h)
    states = torch.cat([mid, wrong])
    ctx = torch.cat([h[:, :2].repeat(2, 1, 1), states[:, None]], 1)
    pred = terminal(m, ctx, cmd.repeat(2, 1, 1), True)
    if increment:
        pred = pred-states
    label = h[:, 3]-h[:, 2] if increment else h[:, 3]
    own, other = (pred-label.repeat(2, 1)).square().mean(-1).split(b)
    return other-own, own


def middle(m,h,a):
    return m.predict(h[:, :2], a[:, :2])[:, -1]


@torch.no_grad()
def screen(m,task):
    z,raw,ids = panel(task,HERE/f"fresh-{task}.npz")
    h=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u=raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    donor=donor_indices(h,np.repeat(ids,3))
    ac=m.action_encoder(u)
    mid=middle(m,h,ac)
    origin=h[:,1]
    out={"ids":ids.tolist()}
    for key,inc in (("change",True),("end",False)):
        measures={}
        for tag,i in (("true",h[:,2]),("forecast",mid)):
            gap,loss=motion_gap(m,h,ac,i,origin+i[donor]-origin[donor],inc)
            measures[tag]=gap.reshape(len(ids),3).tolist()
        out[key]=measures
    return out


@torch.no_grad()
def fork_screen(m,task):
    from witness_switch import pair_metrics
    source="aligned-natural" if task=="reacher" else "choice-branches"
    follow="aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{source}-{task}.npz") as first,np.load(HERE/f"{follow}-{task}.npz") as after:
        np.testing.assert_array_equal(first["ids"],after["ids"])
        ids=first["ids"].tolist()
        pre,x,prefix,actions=[torch.from_numpy(first[k]) for k in ("pre","end","prefix","branches")]
        y,common=torch.from_numpy(after["end"]),torch.from_numpy(after["action"])
        dist=after["dist"]
    n,k=actions.shape[:2]
    c1=torch.cat([prefix[:,None].expand(-1,k,-1,-1),actions[:,:,None]],2)
    mid=m.predict(pre.repeat_interleave(k,0),m.action_encoder(c1.flatten(0,1)))[:,-1].reshape_as(x)
    past=pre[:,None,1:].expand(-1,k,-1,-1)
    c2=torch.cat([prefix[:,None,-1:].expand(-1,k,-1,-1),actions[:,:,None],common.reshape(n,1,1,-1).expand(-1,k,-1,-1)],2)
    ac=m.action_encoder(c2.flatten(0,1))
    ii,jj=torch.triu_indices(k,k,1)
    def read(st):
        h=torch.cat([past,st[:,:,None]],2).flatten(0,1)
        return torch.cat([terminal(m,hb,ab) for hb,ab in zip(h.split(64),ac.split(64))]).reshape_as(y)
    out={"ids":ids}
    for tag,states in (("image",x),("generated",mid)):
        # grid[i,j] uses recipient i's genuine command history and source j's state.
        grid=torch.stack([read(states[:,j:j+1].expand(-1,k,-1)) for j in range(k)],2)
        changes=grid-states[:,None]
        losses=(changes-(y-x)[:,:,None]).square().mean(-1)
        gap=(losses[:,ii,jj]+losses[:,jj,ii]-losses[:,ii,ii]-losses[:,jj,jj])/2
        factual=grid[:,torch.arange(k),torch.arange(k)]
        row=pair_metrics((factual[:,:,None]-y[:,None]).square().mean(-1).numpy(),dist)
        # Put the identical factual endpoint into all counterfactual cells.
        placebo=(factual[:,:,None]-states[:,None]-(y-x)[:,:,None]).square().mean(-1)
        row["placebo"]=(.5*(placebo[:,ii,jj]+placebo[:,jj,ii]-placebo[:,ii,ii]-placebo[:,jj,jj])).tolist()
        row["gaps"]=gap.tolist()
        row["energy"]=(y-x).square().mean((1,2)).tolist()
        out[tag]=row
    return out


def run(task,reciprocal=False):
    m,x,raw,ids,*_=assemble(task)
    sets,plans=views(task,ids)
    out={"screen":screen(m,task),"test":{k:r[0] for k,r in sets.items()},"seeds":{}}
    layer=m.pred_proj.net[-1]
    init=copy.deepcopy(layer.state_dict())
    for seed in (117,941):
        rng=torch.Generator().manual_seed(seed)
        order=torch.randperm(len(ids),generator=rng)[:80]
        fit=torch.arange(len(x)).reshape(-1,3)[order].flatten()
        h=x[fit]
        a=m.action_encoder(raw[fit]).detach()
        nn=donor_indices(h,np.repeat(ids[order],3))
        batches=[torch.randperm(len(h),generator=rng)[:16] for _ in range(32)]
        row={"train":ids[order].tolist(),"arms":{}}
        modes=("two","origin","stop","end","wrong") if reciprocal else ("two","origin","end","motion","wrong")
        for mode in modes:
            layer.load_state_dict(init)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=3e-5,weight_decay=.001)
            active=[]
            for ix in batches:
                j=nn[ix]
                if reciprocal:
                    ix=torch.cat([ix,j])
                obs=h[ix]
                ac=a[ix]
                p=middle(m,obs,ac)
                ctx=torch.cat((obs[:,:2],p[:,None]),1)
                teacher=m.predict(obs[:,:3],ac)
                ordinary=(teacher-obs[:,1:]).square().mean()+(terminal(m,ctx,ac)-obs[:,3]).square().mean()
                inc=mode!="end"
                if reciprocal:
                    half=len(ix)//2
                    with torch.no_grad():
                        clean,_=motion_gap(m,obs,ac,obs[:,2],obs[:,1]+(obs[:,2]-obs[:,1]).roll(half,0),inc)
                    other=obs[:,1]+(p-obs[:,1]).roll(half,0)
                    if mode=="stop":
                        other=other.detach()
                else:
                    with torch.no_grad():
                        clean,_=motion_gap(m,obs,ac,obs[:,2],obs[:,1]+h[j,2]-h[j,1],inc)
                        other=obs[:,1]+middle(m,h[j],a[j])-h[j,1]
                gap,one=motion_gap(m,obs,ac,p,other,inc)
                if reciprocal:
                    clean=(clean[:half]+clean[half:])/2
                    gap=(gap[:half]+gap[half:])/2
                if mode=="wrong":
                    clean=clean.roll(1)
                missed=(clean>0)&(gap<clean)
                active.append(int(missed.sum()))
                loss=ordinary
                if mode!="two":
                    aux=one.mean() if mode=="motion" else ((clean-gap).clamp_min(0)*(clean>0)).mean()
                    grad=torch.autograd.grad(aux,p,retain_graph=True)[0].detach()
                    ref=(p.detach()-obs[:,2])*(2/p.numel())
                    loss=loss+(p*grad).sum()*(ref.norm()/grad.norm().clamp_min(1e-15))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            layer.requires_grad_(False)
            stats=test(m,m.predict,sets,plans)
            stats["screen"]=screen(m,task)
            if reciprocal:
                stats["fork"]=fork_screen(m,task)
            stats["active"]=active
            row["arms"][mode]=stats
        layer.load_state_dict(init)
        out["seeds"][str(seed)]=row
        stem="reciprocal-origin" if reciprocal else "motion-origin"
        (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in (a for a in sys.argv[1:] if a!="--reciprocal"):
        run(task,"--reciprocal" in sys.argv)
