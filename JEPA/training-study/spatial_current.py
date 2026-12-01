"""Read physical ordering using unlabelled endpoint images and the minimum-energy grid flow."""
import json
import sys
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from method_pilot import HERE,model_for
from motion_train import choose
from protected_pixels import images


@lru_cache(maxsize=8)
def cosine_basis(n):
    k=np.arange(n)[:,None]
    basis=np.cos(np.pi*(np.arange(n)+.5)*k/n)*np.sqrt(2/n)
    basis[0]/=np.sqrt(2)
    return basis


def coordinates(fields,kind):
    """Neumann grid Laplacian pseudoinverse; difference of constant modes is excluded."""
    n,h,w,c = fields.shape
    if kind=="scrambled":
        ix=np.random.default_rng(61977).permutation(h*w)
        fields=fields.reshape(n,h*w,c)[:,ix].reshape(n,h,w,c)
    planes=fields.astype(np.float64).transpose(0,3,1,2)
    coeff=(cosine_basis(h)@planes@cosine_basis(w).T).transpose(0,2,3,1)
    coeff[:,0,0]=0
    eig=4*np.sin(np.pi*np.arange(h)/(2*h))[:,None]**2+4*np.sin(np.pi*np.arange(w)/(2*w))[None]**2
    eig[0,0]=1.
    if kind=="smooth":
        freqs=eig.ravel()[1:]
        def modes(w):
            return w.sum()**2/(w@w)
        target=modes(1/freqs)
        lo,hi=0.,1.
        while modes(np.exp(-hi*(freqs-freqs.min())))>target:
            hi*=2
        for _ in range(32):
            t=(lo+hi)/2
            if modes(np.exp(-t*(freqs-freqs.min())))>target:
                lo=t
            else:
                hi=t
        coeff*=np.exp(-hi*eig/2)[None,:,:,None]
    elif kind!="local":
        coeff/=np.sqrt(eig)[None,:,:,None]
    return coeff.reshape(n,-1)


def distances(x):
    x=x.astype(np.float64)
    x=x-x.mean(1,keepdims=True)
    gram=x@x.swapaxes(1,2)
    diag=gram.diagonal(axis1=1,axis2=2)
    return (diag[:,:,None]+diag[:,None,:]-2*gram).clip(min=0)


def scoring(c,d):
    n,k=d.shape[:2]
    a,b,g=np.array([(a,b,g) for a,b in combinations(range(k),2) for g in range(k) if g not in (a,b)]).T
    p=d[:,a,g]-d[:,b,g]
    keep=np.abs(p)>.01*np.ptp(d,axis=(1,2))[:,None]
    correct=(1+np.sign(p)*np.sign(c[:,a,g]-c[:,b,g]))/2
    got,best=choose(c,d,True)
    return dict(correct=(correct*keep).sum(1).tolist(),count=keep.sum(1).tolist(),
                regret=(got-best).mean(1).tolist())


@torch.no_grad()
def run(task,independent=False):
    from protected_pixels import resize
    with np.load(HERE/f"tick-pixels-{task}.npz") as data:
        rgb,dist,ids,adim=[data[k] for k in ("goal","physical","ids","u")]
    if independent:
        from action_frame_coordinates import run as render
        from channel_reference import prepare
        _,_,train,_,_=prepare(task)
        blocked=set(ids)|set(train)
        ids,_,_,goals,_,dist=render(task,True,blocked,return_images=True)
        assert len(ids)>0 and set(ids).isdisjoint(blocked)
        rgb=resize(torch.from_numpy(goals)).numpy()
        ids=np.asarray(ids)
    n,k=rgb.shape[:2]
    raw=rgb.reshape(-1,*rgb.shape[2:])
    m=model_for(task,adim.shape[-1]//5).eval()
    patches,cls=[],[]
    for q in torch.from_numpy(raw).split(12):
        im=images(q[:,None])[:,0]
        im=F.interpolate(im,(224,224),mode="bilinear",align_corners=False,antialias=True)
        tokens=m.encoder(im,interpolate_pos_encoding=True).last_hidden_state
        cls.append(m.projector(tokens[:,0]).numpy())
        hw=int((tokens.shape[1]-1)**.5)
        patches.append(tokens[:,1:].reshape(len(q),hw,hw,-1).numpy())
    res={"cls":scoring(distances(np.concatenate(cls).reshape(n,k,-1)),dist)}
    for tag,fields in (("rgb",raw),("patch",np.concatenate(patches))):
        for kind in ("local","current","scrambled","smooth"):
            ds=np.stack([distances(coordinates(f,kind)[None])[0] for f in fields.reshape(n,k,*fields.shape[1:])])
            res[f"{tag}_{kind}"]=scoring(ds,dist)
    stem="spatial-current-independent" if independent else "spatial-current"
    (HERE/f"{stem}-{task}.json").write_text(json.dumps(dict(ids=ids.tolist(),scores=res),allow_nan=False))
    print(task,{k:round(sum(v["correct"])/sum(v["count"]),3) for k,v in res.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in (s for s in sys.argv[1:] if not s.startswith("--")):
        run(task,"--independent" in sys.argv)
