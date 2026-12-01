"""Learn only the part of a logged action contrast that exceeds estimated between-start noise."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from action_moment import collect,ridge
from method_pilot import HERE,ROOT,SEEDS,panel,model_for
from motion_train import measure


def build(model,x,u,target):
    ac=model.action_encoder(u)
    mid=model.predict(x[:,:2],ac[:,:2])[:,-1:]
    h=torch.cat([x[:,:2],mid],1)
    feat=collect(model,h,ac)
    pred=model.pred_proj.net[-1](feat.float()).double()
    return dict(x=x.flatten(1).double(),h=h,u=ac,raw=u[:,2].double(),feat=feat,pred=pred,r=target.double()-pred)


def pick(data,idx,ids,same_action=False):
    hist=data["x"][idx]
    dist=torch.cdist(hist,hist)
    dist[ids[idx,None]==ids[idx][None]]=torch.inf
    if same_action:
        act=data["raw"][idx]
        ad=torch.cdist(act,act)
        # Among the nearest third of other windows by history, select the closest command.
        keep=dist.topk(max(2,len(idx)//3),largest=False).indices
        j=keep.gather(1,ad.gather(1,keep).argmin(1,keepdim=True)).flatten()
    else:
        j=dist.argmin(1)
    return idx,idx[j]


def query(model,d,i,j):
    def exchanged(a,b):
        ctrl=torch.cat([d["u"][a,:2],d["u"][b,2:3]],1)
        return collect(model,d["h"][a],ctrl)
    feat=.5*((exchanged(i,j)-d["feat"][i])+(d["feat"][j]-exchanged(j,i)))
    direction=F.normalize(feat@model.pred_proj.net[-1].weight.double().T,dim=1)
    scalar=((d["r"][j]-d["r"][i])*direction).sum(1)
    distance=(d["x"][j]-d["x"][i]).norm(dim=1)
    return feat,direction,scalar,distance


def radius(reference,dist,unit,distance):
    projected=(unit@reference.T).abs()/dist.clamp_min(1e-7)[None]
    return projected.quantile(.9,dim=1)*distance


def shrink(value,noise):
    return value.sign()*(value.abs()-noise).clamp_min(0)


@torch.no_grad()
def run(task):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,raw=(torch.cat([a[k] for a in parts]) for k in (0,1))
    groups=np.concatenate([a[2] for a in parts])
    ids=torch.arange(len(groups)).repeat_interleave(3)
    test=panel(task,HERE/f"fresh-{task}.npz")
    model=model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    head=model.pred_proj.net[-1]
    init=head.weight.clone()
    x=z.unfold(1,4,1).transpose(2,3).flatten(0,1)
    u=raw.unfold(1,3,1).transpose(2,3).flatten(0,1)
    train=build(model,x[:,:3],u,x[:,3])
    evaluation={}
    for tag,stem,cross in (("primary","choice-branches","crossed-replay"),("repeat","segment-validation-branches","crossed-repeat")):
        path=HERE/f"{cross}-{task}.npz"
        if not path.exists():
            continue
        with np.load(path) as f,np.load(HERE/f"{stem}-{task}.npz") as b:
            b=dict(b)
            assert np.array_equal(b["ids"],f["ids"]) and not set(groups)&set(f["ids"])
            mate=torch.from_numpy(f["mate"])
            i=torch.where(torch.arange(len(mate))<mate)[0]
            j=mate[i]
            assert torch.equal(mate[j],i) and len(i)*2==len(mate)
            real,other=torch.from_numpy(b["end"][:,0]).double(),torch.from_numpy(f["other"]).double()
            pre,cmd,prev=[torch.from_numpy(b[k]) for k in ("pre","branches","prefix")]
            d=build(model,pre,torch.cat([prev,cmd[:,:1]],1),real)
            feat,v,point,dist=query(model,d,i,j)
            true_act=.5*((other[i]-real[i])+(real[j]-other[j]))
            true_context=.5*((other[j]-real[i])+(real[j]-other[i]))
            torch.testing.assert_close(true_act+true_context,real[j]-real[i])
            missing=true_act-feat@init.double().T
            actual=(missing*v).sum(1)
            evaluation[tag]=(b,v,point,dist,actual,missing.square().sum(1),i,j)
    base=measure(model,evaluation["primary"][0],test,task)
    out={"ids":{k:v[0]["ids"].tolist() for k,v in evaluation.items()},"base":base,"splits":{}}
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed)
        split=torch.randperm(len(groups),generator=gen)
        fit,cal=(torch.where(torch.isin(ids,part))[0] for part in (split[:80],split[80:]))
        ni,nj=pick(train,cal,ids,True)
        noise=train["r"][nj]-train["r"][ni]
        span=(train["x"][nj]-train["x"][ni]).norm(dim=1)
        i,j=pick(train,fit,ids)
        feat,v,point,dist=query(model,train,i,j)
        width=radius(noise,span,v,dist)
        robust=shrink(point,width)
        # Keep the ordinary factual two-step fit identical across the training arms.
        # Fit additional final-layer corrections to targets after accounting for its own action change.
        ordinary=ridge(train["feat"][fit],train["r"][fit])
        movement=train["feat"][cal]@ordinary
        step=((movement*train["r"][cal]).sum()/movement.square().sum().clamp_min(1e-15)).clamp(0,1)
        ordinary*=step
        current=(feat@ordinary*v).sum(1)
        # Distance from the ordinary correction to the interval, signed toward the interval.
        pending=point-current
        selected=shrink(pending,width)
        fitted={
            "ordinary":torch.zeros_like(ordinary),
            "point":ridge(feat,pending[:,None]*v),
            "interval":ridge(feat,selected[:,None]*v),
            "swapped_width":ridge(feat,shrink(pending,width.roll(1))[:,None]*v),
        }
        for k in ("point","swapped_width"):
            fitted[k+"_matched"]=fitted[k]*(fitted["interval"].norm()/fitted[k].norm().clamp_min(1e-15))
        row={"fit":groups[split[:80]].tolist(),"cal":groups[split[80:]].tolist(),
             "active":float((selected!=0).double().mean()),"tests":{},"arms":{}}
        for tag,(b,vv,q,dd,t,energy,left,right) in evaluation.items():
            w=radius(noise,span,vv,dd)
            cut=shrink(q,w)
            row["tests"][tag]={"left":left.tolist(),"right":right.tolist(),"gap":q.tolist(),"radius":w.tolist(),
                "truth":t.tolist(),"baseline":energy.tolist(),"accepted":(cut!=0).tolist(),
                "point_gain":(2*q*t-q.square()).tolist(),"interval_gain":(2*cut*t-cut.square()).tolist(),
                "covered":((q-t).abs()<=w).tolist(),"active_correct":(cut*t>0).tolist()}
        for mode,change in fitted.items():
            head.weight.copy_(init+(ordinary+change).T.float())
            row["arms"][mode]=measure(model,evaluation["primary"][0],test,task)
        head.weight.copy_(init)
        out["splits"][str(seed)]=row
    (HERE/f"contrast-interval-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
