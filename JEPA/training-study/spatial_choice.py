"""Cross local dynamics and global/patch goal geometry on exactly the same physical plans."""
import sys
import json
import numpy as np
import torch
from choice_pixels import images
from episodic_displacement import rollout,cost,probe
from method_pilot import HERE,ROOT,model_for
from motion_train import choose
from source_transport import data,Dynamics


def separated(v):
    return v[...,:2048].reshape(*v.shape[:-1],8,16,16),v[...,2048:]


@torch.no_grad()
def build(task,model=None):
    if model is None:
        with np.load(ROOT/"prospective"/task/"observations.npz") as src:
            model=model_for(task,len(src["sd"])).eval()
    model.eval()
    basis=torch.linalg.qr(torch.randn(192,8,generator=torch.Generator().manual_seed(5819))).Q
    def encode(raw):
        vals=[]
        for frame in raw.reshape(-1,*raw.shape[-3:]).split(8):
            rgb=images(frame[:,None])[:,0]
            if rgb.shape[-2:]!=(224,224):
                rgb=torch.nn.functional.interpolate(rgb,(224,224),mode="bilinear",align_corners=False,antialias=True)
            t=model.encoder(rgb,interpolate_pos_encoding=True).last_hidden_state
            patch=(t[:,1:]@basis).transpose(1,2).flatten(1)
            vals.append(torch.cat((patch,model.projector(t[:,0])),1))
        return torch.cat(vals).reshape(*raw.shape[:-3],-1)
    x,u,ids,views=data(task,encode)
    return model,x,u,ids,views


def differences(z):
    i,j=torch.triu_indices(z.shape[1],z.shape[1],offset=1)
    return z[:,j]-z[:,i]


def bridge(source,target):
    # A zero displacement has to map to zero. Calibrate on separate training episodes.
    x=differences(source.flatten(2)).double()
    y=differences(target.flatten(2)).double()
    def factors(x,y):
        x,y=x.flatten(0,1),y.flatten(0,1)
        eig,v=torch.linalg.eigh(x@x.T)
        a=x.T@v
        b=v.T@y
        return a,b,eig.clamp_min(0),x.square().sum(1).mean().clamp_min(1e-16)
    def weight(parts,lam):
        a,b,e,scale=parts
        return a@(b/(e[:,None]+lam*scale))
    first=factors(x[:48],y[:48])
    best=min((float((x[48:]@weight(first,lam)-y[48:]).square().mean()),lam) for lam in (.001,.01,.1,1.,10.))
    return weight(factors(x,y),best[1]).float(),best[1]


def train(z,u,seed,order,steps):
    torch.manual_seed(seed)
    model=Dynamics(u.shape[-1],8,16)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    gen=torch.Generator().manual_seed(seed+315)
    x=z.flatten(-2)[...,order].reshape_as(z)
    for j in range(steps):
        ix=torch.randperm(len(x),generator=gen)[:16]
        t=torch.randint(3,(len(ix),1),generator=gen)+torch.arange(4)
        obs=x[ix[:,None],t]
        pred,_=model(obs[:,0],u[ix[:,None],t[:,:3]],"delta")
        loss=(pred-obs[:,1:]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return model.eval()


def score(q,y,truth,tag):
    if tag=="fork":
        return probe(q,y,truth)
    c=cost(q,y)[:,:,0].numpy()
    return {"success":choose(c,truth[0])[0].tolist(),"distance":choose(c,truth[1])[0].tolist()}


@torch.no_grad()
def evaluation(native,model,views,mean,scale,order,pc,cp):
    inverse=order.argsort()
    out={}
    for tag,(ids,start,actions,goals,truth) in views.items():
        h,s=separated(start)
        end,g=separated(goals)
        n,k=actions.shape[:2]
        raw=actions.flatten(0,1)
        q=rollout(native.predict,s[:,None].repeat_interleave(k,0),native.action_encoder(raw))[:,-1].reshape(n,k,-1)
        p0=((h-mean)/scale).flatten(-2)[...,order].reshape_as(h)
        chunks=[]
        for x,a in zip(p0.repeat_interleave(k,0).split(48),raw.split(48)):
            pred,_=model(x,a,"delta")
            chunks.append(pred[:,-1])
        p=torch.cat(chunks).flatten(-2)[...,inverse].reshape(n,k,8,16,16)*scale+mean
        p,h,end=p.flatten(2),h.flatten(1),end.flatten(2)
        vz=s[:,None]+(p-h[:,None])@pc
        vp=h[:,None]+(q-s[:,None])@cp
        options={"native_cls":(q,g),"local_patch":(p,end),"local_cls":(vz,g),"native_patch":(vp,end),
                 "wrong_plan_cls":(vz.roll(1,1),g),"wrong_plan_patch":(p.roll(1,1),end)}
        if tag=="fork":
            options.update(true_cls=(g,g),true_patch=(end,end),
                           true_patch_to_cls=(s[:,None]+(end-h[:,None])@pc,g),
                           true_cls_to_patch=(h[:,None]+(g-s[:,None])@cp,end))
        out[tag]={k:score(*v,truth,tag) for k,v in options.items()}
    return out


def run(task,seeds,steps):
    native,train_frames,u,ids,views=build(task)
    assert all(set(ids).isdisjoint(v[0]) for v in views.values())
    patch,cls=separated(train_frames)
    center=patch.mean((0,1))
    scale=(patch-center).square().mean().sqrt().clamp_min(1e-8)
    pc,lpc=bridge(patch,cls)
    cp,lcp=bridge(cls,patch)
    order=torch.arange(256)
    perm=torch.randperm(256,generator=torch.Generator().manual_seed(28471))
    # Check the quantity held fixed by the intervention before training.
    x=patch[:4,:,0].flatten(2).double()
    torch.testing.assert_close(torch.cdist(x,x),torch.cdist(x[:,:,perm],x[:,:,perm]))
    out={"train":ids,"ids":{k:v[0] for k,v in views.items()},"ridge":[lpc,lcp],"seeds":{}}
    for seed in seeds:
        row={}
        for label,indices in (("local",order),("scrambled",perm)):
            model=train((patch-center)/scale,u,seed,indices,steps)
            row[label]=evaluation(native,model,views,center,scale,indices,pc,cp)
        out["seeds"][str(seed)]=row
        (HERE/f"spatial-choice-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in sys.argv[1:]:
        run(t,(117,941),160)
