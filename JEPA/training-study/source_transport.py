"""Can small action models select the right goal when every predicted value comes from observed patches?"""
import json
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from choice_pixels import prepare
from episodic_displacement import branch_data,probe,cost
from method_pilot import HERE
from motion_train import choose


def patches(frames):
    # Deterministic patch averages make the state coordinates identical in training and planning.
    dims=frames.shape[:-3]
    x=frames.reshape(-1,*frames.shape[-3:])
    blocks=[F.adaptive_avg_pool2d(v.permute(0,3,1,2).float()/255,(32,32)) for v in x.split(24)]
    return torch.cat(blocks).reshape(*dims,3,32,32)


def data(task,encode=patches):
    if task=="pusht":
        with np.load(HERE/"logged-forks-raw-pusht.npz") as f:
            raw=torch.from_numpy(f["frames"])
            act=torch.from_numpy(f["actions"])
            train=encode(raw[:64,0])
            test=encode(raw[80:,:,[0,-1]])
            groups=f["groups"]
            return train,act[:64,0],groups[:64].tolist(),{
                "fork":(groups[80:].tolist(),test[:,0,0],act[80:],test[:,:,-1],f["dist"][80:])}
    raw,act,plan,ids=prepare(task)
    train=encode(raw[:64])
    held=encode(raw[96:][:,[0,-1]])
    d=json.loads((HERE/f"transition-physics-{task}.json").read_bytes())
    assert ids[96:].tolist()==d["groups"]
    panels={"plan":(d["groups"],held[:,0],plan,held[:,1:2],(np.asarray(d["success"]),np.asarray(d["error"])))}
    if task=="tworooms":
        groups,h,y,prev,arms,dist=branch_data(task,ids[:64])
    elif task=="reacher":
        with np.load(HERE/"reacher-aligned-fork-rgb.npz") as rgb,np.load(HERE/"aligned-actions-external-reacher.npz") as obs,np.load(HERE/"reacher-appearance-field.npz") as cal:
            np.testing.assert_array_equal(rgb["ids"],obs["ids"])
            ix=~np.isin(rgb["ids"],np.r_[ids[:64],cal["fit"]])
            groups=rgb["ids"][ix].tolist()
            h,y=torch.from_numpy(rgb["pre"][ix]),torch.from_numpy(rgb["end"][ix,1:])
            prev,arms=torch.from_numpy(obs["prefix"][ix]),torch.from_numpy(obs["branches"][ix,1:])
            dist=obs["dist"][ix,1:,1:]
    else:
        return train,act[:64],ids[:64].tolist(),panels
    n,k=arms.shape[:2]
    commands=torch.cat((prev[:,None,1:2].expand(n,k,1,-1),arms[:,:,None]),2)
    panels["fork"]=(groups,encode(h[:,1]),commands,encode(y),dist)
    return train,act[:64],ids[:64].tolist(),panels


class Dynamics(nn.Module):
    def __init__(self,action_dim,channels=3,side=32):
        super().__init__()
        self.action=nn.Linear(action_dim,12)
        self.features=nn.Sequential(nn.Conv2d(14+channels,24,5,padding=2),nn.SiLU(),
                                    nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,channels,3,padding=1))
        nn.init.zeros_(self.features[-1].weight)
        nn.init.zeros_(self.features[-1].bias)
        axis=torch.linspace(-1,1,side)
        v,h=torch.meshgrid(axis,axis,indexing="ij")
        self.register_buffer("grid",torch.stack((h,v))[None])

    def forward(self,start,commands,mode):
        source=start
        base=self.grid.expand(len(start),-1,-1,-1)
        positions=base
        previous=start
        outputs=[]
        jumps=[]
        for a in commands.unbind(1):
            act=self.action(a)[:,:,None,None].expand(-1,-1,*start.shape[-2:])
            field=self.features(torch.cat((previous,base,act),1))
            if mode=="delta":
                previous=previous+field
            else:
                jump=base+field[:,:2].tanh()*.5
                jumps.append(jump)
                if mode=="source":
                    positions=sample(positions,jump)
                    previous=sample(source,positions)
                else:
                    previous=sample(previous,jump)
            outputs.append(previous)
        return torch.stack(outputs,1),jumps


def sample(image,grid):
    return F.grid_sample(image,grid.permute(0,2,3,1),padding_mode="border",align_corners=True)


def identical_fields(start,jumps,mode,identity):
    current=start
    positions=identity.expand(len(start),-1,-1,-1)
    for jump in jumps:
        if mode=="source":
            positions=sample(positions,jump)
            current=sample(start,positions)
        else:
            current=sample(current,jump)
    return current


@torch.no_grad()
def evaluate(model,panels,mode):
    results={}
    for tag,(ids,start,u,goals,dist) in panels.items():
        n,k=u.shape[:2]
        predictions={"trained":[],"same_fields":[],"wrong_actions":[]}
        for s,a in zip(start.split(8),u.split(8)):
            s=s.repeat_interleave(k,0)
            seq,fields=model(s,a.flatten(0,1),mode)
            terminal=seq[:,-1]
            if fields:
                torch.testing.assert_close(terminal,identical_fields(s,fields,mode,model.grid))
                other=identical_fields(s,fields,"source" if mode=="recurrent" else "recurrent",model.grid)
            else:
                other=terminal
            predictions["trained"].append(terminal)
            predictions["same_fields"].append(other)
            predictions["wrong_actions"].append(terminal.reshape(-1,k,*terminal.shape[1:]).roll(1,1).flatten(0,1))
        dest={}
        for name,v in predictions.items():
            q=torch.cat(v).reshape(n,k,-1)
            y=goals.flatten(2)
            if tag=="fork":
                dest[name]=probe(q,y,dist)
            else:
                c=cost(q,y)[:,:,0].numpy()
                dest[name]={"success":choose(c,dist[0])[0].tolist(),"distance":choose(c,dist[1])[0].tolist()}
        if tag=="fork":
            dest["true_images"]=probe(y,y,dist)
        results[tag]=dest
    return results


def fit(task,seed,steps,modes,dataset,stem):
    train,u,ids,tests=dataset
    assert all(set(ids).isdisjoint(v[0]) for v in tests.values())
    out={"train":ids,"ids":{k:v[0] for k,v in tests.items()},"seed":seed,"steps":steps,"arms":{}}
    for mode in modes:
        torch.manual_seed(seed)
        m=Dynamics(u.shape[-1],train.shape[-3],train.shape[-1])
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001)
        gen=torch.Generator().manual_seed(seed+315)
        for j in range(steps):
            row=torch.randperm(len(train),generator=gen)[:16]
            t=torch.randint(3,(len(row),1),generator=gen)+torch.arange(4)
            obs=train[row[:,None],t]
            seq,_=m(obs[:,0],u[row[:,None],t[:,:3]],mode)
            loss=(seq-obs[:,1:]).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        out["arms"][mode]=evaluate(m,tests,mode)
        (HERE/f"{stem}-{task}-{seed}-{steps}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,mode,flush=True)


def run(task,seed,steps,modes):
    fit(task,seed,steps,modes,data(task),"source-transport")


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:] or ("delta","recurrent","source"))
