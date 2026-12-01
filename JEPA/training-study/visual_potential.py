"""Screen path-additive state coordinates learned from RGB and existing action logs."""
import json
import sys

import numpy as np
import torch
from torch import nn

from action_potential import regression
from integrable_controls import controls,system
from method_pilot import HERE,ROOT
from motion_train import choose
from source_transport import data
from witness_switch import pair_metrics


class ImageMoments:
    def __init__(self):
        self.centers=None

    def __call__(self,frames):
        shape=frames.shape[:-3]
        x=frames.reshape(-1,*frames.shape[-3:])[:,::2,::2]
        if self.centers is None:
            # Learn common colors from training pixels only, retaining rare foreground colors.
            sampled=x[::max(1,len(x)//128),::3,::3].reshape(-1,3).long()//16
            code=sampled@torch.tensor([256,16,1])
            hist=code.bincount(minlength=4096).float()
            vals=(torch.cartesian_prod(*[torch.arange(16)]*3).float()+.5)*16
            weight=hist.sqrt()
            ix=weight.argmax()
            centers=[vals[ix]]
            nearest=(vals-centers[0]).square().sum(-1)
            for _ in range(15):
                ix=(weight*nearest).argmax()
                centers.append(vals[ix])
                nearest=torch.minimum(nearest,(vals-centers[-1]).square().sum(-1))
            c=torch.stack(centers)
            for _ in range(8):
                label=torch.cdist(vals,c).argmin(-1)
                mass=torch.zeros(16).index_add_(0,label,weight)
                total=torch.zeros(16,3).index_add_(0,label,vals*weight[:,None])
                c=torch.where(mass[:,None]>0,total/mass.clamp_min(1)[:,None],c)
            self.centers=c
        h,w=x.shape[1:3]
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing="ij")
        geom=torch.stack((torch.ones_like(xx),xx,yy,xx.square(),xx*yy,yy.square()),-1).reshape(-1,6)
        items=[]
        for batch in x.split(16):
            b=len(batch)
            labels=torch.cdist(batch.reshape(-1,3).float(),self.centers).argmin(-1).reshape(b,-1)
            labels=labels+torch.arange(b)[:,None]*16
            sums=torch.zeros(b*16,6).index_add_(0,labels.flatten(),geom.repeat(b,1)).reshape(b,16,6)
            moment=sums[:,:,1:]/(sums[:,:,:1]+1)
            items.append(torch.cat((sums[:,:,:1]/(h*w),moment),-1).flatten(1))
        return torch.cat(items).reshape(*shape,-1)


def dataset(task,encode=None):
    encode=ImageMoments() if encode is None else encode
    if task!="pusht":
        return data(task,encode)
    with np.load(HERE/"logged-forks-raw-pusht.npz") as f:
        x=torch.from_numpy(f["frames"])
        u=torch.from_numpy(f["actions"])
        groups=f["groups"]
        z=encode(x[:64].flatten(0,1))
        goal=encode(x[80:,:,-1])
        start=encode(x[80:,0,0])
        return z,u[:64].flatten(0,1),np.repeat(groups[:64],6).tolist(),{
            "fork":(groups[80:].tolist(),start,u[80:],goal,f["dist"][80:])}


def measure(p,y,d,tag):
    cost=(p[:,:,None]-y[:,None]).square().mean(-1).numpy()
    if tag=="fork":
        return pair_metrics(cost,d)
    return {"distance":choose(cost[:,:,0],d[1])[0].tolist(),"success":choose(cost[:,:,0],d[0])[0].tolist()}


def stepfit(z,a,seed):
    torch.manual_seed(seed)
    state=z.shape[-1]
    model=nn.Linear(state+a.shape[-1],state,dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    opt=torch.optim.AdamW(model.parameters(),lr=.008,weight_decay=.001)
    gen=torch.Generator().manual_seed(seed+123)
    def step(h,u):
        return h+model(torch.cat((h,u),-1))
    for _ in range(400):
        row=torch.randint(len(z),(48,),generator=gen)
        t=torch.randint(4,(48,),generator=gen)
        mid=step(z[row,t],a[row,t])
        end=step(mid,a[row,t+1])
        loss=(mid-z[row,t+1]).square().mean()+(end-z[row,t+2]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return step


def run(task,confirm=False):
    encode=ImageMoments()
    z,u,ids,tests=dataset(task,encode)
    ids=np.array(ids)
    if confirm:
        blocked=set(ids)
        for case in tests.values():
            blocked.update(case[0])
        dest=HERE/f"potential-test-images-{task}.npz"
        if not dest.exists():
            from action_frame_coordinates import run as render
            render(task,True,blocked)
        with np.load(dest) as f:
            keep=~np.isin(f["ids"],list(blocked))
            assert keep.all() and len(keep)>0
            tests={"fork":(f["ids"][keep].tolist(),encode(torch.from_numpy(f["start"][keep])),
                           torch.from_numpy(f["actions"][keep]),encode(torch.from_numpy(f["goal"][keep])),f["dist"][keep])}
    unique=np.unique(ids)
    assert all(set(ids).isdisjoint(t[0]) for t in tests.values())
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        off=torch.tensor(f["mean"]/f["sd"]).double()
    out={"test":{k:t[0] for k,t in tests.items()},"seeds":{}}
    for seed in (117,941,2027):
        rng=np.random.default_rng(seed)
        select=rng.permutation(unique)[:int(.8*len(unique))]
        fit=np.flatnonzero(np.isin(ids,select))
        # Standardize image features from the fit set before CCA ridge regularization.
        mu=z[fit].mean((0,1)).double()
        sd=z[fit].std((0,1)).double().clamp_min(.02)
        img=(z.double()-mu)/sd
        a=controls(u,off)
        row={"train":select.tolist(),"arms":{}}
        for mode in ("integrable","wrong","pca","unrestricted"):
            state,motor,boundary,_=system(img[fit],u[fit],off,mode)
            if mode=="pca":
                deltas=(img[fit,1:]-img[fit,:-1]).flatten(0,1)
                state=torch.linalg.svd(deltas,full_matrices=False).Vh[:len(off)].T
                motor=regression(a[fit].flatten(0,1),deltas@state)
                boundary=torch.zeros_like(state)
            coord=img@state
            scale=coord[fit].std((0,1)).clamp_min(1e-7)
            center=coord[fit].mean((0,1))
            zc=(coord-center)/scale
            learner=stepfit(zc[fit],a[fit],seed)
            stats={}
            with torch.no_grad():
                for tag,(_,start,raw,goal,truth) in tests.items():
                    start=(start.double()-mu)/sd
                    goal=(goal.double()-mu)/sd
                    v0=(start@state-center)/scale
                    y=(goal@state-center)/scale
                    acts=controls(raw,off)
                    code=v0[:,None]+(acts.sum(2)@motor-(start@boundary)[:,None])/scale
                    dyn=v0[:,None].expand(-1,acts.shape[1],-1)
                    for a_t in acts.unbind(2):
                        dyn=learner(dyn,a_t)
                    stats[tag]={"summed":measure(code,y,truth,tag),"two":measure(dyn,y,truth,tag),
                                "wrong_plan":measure(code.roll(1,1),y,truth,tag)}
                    if tag=="fork":
                        stats[tag]["images"]=measure(y,y,truth,tag)
                        # Evaluate how well the state coordinates represent real within-start
                        # alternatives, removing common goal/pose offsets.
                        cc=code-code.mean(1,keepdim=True)
                        yy=y-y.mean(1,keepdim=True)
                        stats[tag]["effect_error"]=(cc-yy).square().mean((1,2)).tolist()
                        stats[tag]["effect_energy"]=yy.square().mean((1,2)).tolist()
            row["arms"][mode]=stats
        out["seeds"][str(seed)]=row
        stem="visual-repeat" if confirm else "visual-potential"
        (HERE/f"{stem}-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in (v for v in sys.argv[1:] if not v.startswith("--")):
        run(task,"--confirm" in sys.argv)
