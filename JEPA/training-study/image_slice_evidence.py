"""Image-only ordinal targets from translations of color mass along image slices."""
from itertools import combinations
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from choice_branches import build
from goal_log_odds import rollout
from method_pilot import HERE,model_for
from symmetric_order_ceiling import orders,cycle_edges
from target_bisector import cost
from trace_offset import test_sets


def features(frames,shuffle=False):
    x=F.adaptive_avg_pool2d(torch.as_tensor(np.asarray(frames)).permute(0,3,1,2).float()/255,(48,48))
    rgb=x.flatten(2)
    if shuffle:
        rgb=rgb[:,:,torch.randperm(48**2,generator=torch.Generator().manual_seed(8209))]
    # Trilinear weights for the eight RGB cube corners form a partition of unity.
    mass=torch.stack([torch.stack([v if (c>>i)&1 else 1-v for i,v in enumerate(rgb.unbind(1))]).prod(0)
                      for c in range(8)],1)
    mass=mass-mass.mean(-1,keepdim=True)
    axis=torch.linspace(-1,1,48)
    row,col=torch.meshgrid(axis,axis,indexing="ij")
    output=[]
    for angle in torch.arange(4)*np.pi/4:
        coord=col*angle.cos()+row*angle.sin()
        bins=((coord.flatten()+2**.5)*16).long().clamp(0,45)
        counts=torch.zeros(len(x),8,46)
        counts.scatter_add_(2,bins[None,None].expand_as(mass),mass)
        output.append(counts.cumsum(-1).flatten(1))
    return torch.stack(output,1)


def distances(frames):
    mats=[]
    for shuffled in (False,True):
        s=features(frames,shuffled)
        mats.extend(torch.cdist(v,v,p=1).double().numpy() for v in s.unbind(1))
    x=torch.as_tensor(np.asarray(frames)).permute(0,3,1,2).float()/255
    x=F.adaptive_avg_pool2d(x,(48,48)).flatten(1)
    mats.append(torch.cdist(x.double(),x.double()).square().numpy())
    return np.stack(mats)


def triples(k):
    return np.array([(i,j,g) for i,j in combinations(range(k),2) for g in range(k) if g not in (i,j)]).T


def votes(mats,ijg):
    i,j,g=ijg
    vals=mats[:,:,j,g]-mats[:,:,i,g]
    norm=mats[:,:,j,g]+mats[:,:,i,g]
    scale=norm.max(axis=(1,2),keepdims=True).clip(min=1e-12)
    tol=1e-6*scale
    agreement=lambda x,eps:np.where((x>eps).all(1),1,np.where((x < -eps).all(1),-1,0))
    total=vals[:,:4].sum(1)
    confidence=np.abs(total)/norm[:,:4].sum(1).clip(min=1e-10)
    consensus=agreement(vals[:,:4],tol)
    matched=np.zeros_like(consensus)
    for n,mask in enumerate(consensus):
        idx=np.argsort(-confidence[n],kind="stable")[:np.count_nonzero(mask)]
        matched[n,idx]=np.sign(total[n,idx])
    return {"unanimous":consensus,"same_coverage":matched,"mean":np.sign(total),
            "shuffled":agreement(vals[:,4:8],tol),"rgb":np.sign(vals[:,8])}


def evaluate(base,gold,vote,eligible,subset):
    changed=(vote!=0)&(vote!=base)&eligible&subset
    gain=(changed&(vote==gold)).sum(1)
    loss=(changed&(base==gold)).sum(1)
    den=(eligible&subset).sum(1)
    w=np.random.default_rng(4272).multinomial(len(den),np.full(len(den),1/len(den)),5000)
    ratio=100*(w@(gain-loss))/(w@den).clip(min=1)
    return {"fixed":int(gain.sum()),"lost":int(loss.sum()),"eligible":int(den.sum()),
            "labeled":int(((vote!=0)&eligible&subset).sum()),"net_pp":float(100*(gain-loss).sum()/max(1,den.sum())),
            "ci":np.quantile(ratio,[.025,.975]).tolist()}


def run(task):
    offset=None
    if task=="reacher":
        with np.load(HERE/"reacher-appearance-field.npz") as f:
            offset=f["offset"]
    def measure(frames):
        frames=np.stack(frames)
        if offset is not None:
            frames=(frames.astype(np.int16)+offset).clip(0,255).astype(np.uint8)
        return distances(frames)
    groups,mats=build(task,image_only=True,image_measure=measure)
    ids,h,pre,act,y,phys=test_sets(task,set())["natural"]
    np.testing.assert_equal(groups,ids)
    m=model_for(task,act.shape[-1]//5).requires_grad_(False).eval()
    with torch.no_grad():
        p=rollout(m,h,pre,act).double().numpy()
    y=y.double().numpy()
    i,j,g=triples(y.shape[1])
    gap=lambda c:c[:,j,g]-c[:,i,g]
    native=cost(p,y)
    base=np.sign(gap(native))
    truth=np.sign(gap(phys))
    pref,_=orders(native,phys)
    cycle=np.stack([cycle_edges(a) for a in pref])
    pairs=list(combinations(range(y.shape[1]),2))
    lookup=lambda a,b:[pairs.index(tuple(sorted((x,y)))) for x,y in zip(a,b)]
    first,second=lookup(i,g),lookup(j,g)
    outside=~(cycle[:,first,second]|cycle[:,second,first])
    stable=outside&(base==np.sign(gap(cost(y,y))))
    eligible=np.abs(gap(phys))>.01
    old=json.loads((HERE/f"coherent-error-readout-{task}.json").read_bytes())
    assert int((stable&eligible&(base!=truth)).sum())==old["persistent"]
    assert int((stable&eligible&(base==truth)).sum())==old["consistently_right"]
    vs=votes(mats,(i,j,g))
    out={"ids":ids,"results":{subset:{k:evaluate(base,truth,v,eligible,mask) for k,v in vs.items()}
        for subset,mask in (("all",np.ones_like(stable)),("stable",stable))}}
    with np.load(HERE/f"tick-pixels-{task}.npz") as bank:
        raw=bank["goal"]
        assert set(ids).isdisjoint(bank["ids"])
        ii,jj,gg=triples(raw.shape[1])
        ref=bank["physical"][:,jj,gg]-bank["physical"][:,ii,gg]
        labels=votes(np.stack([distances(x) for x in raw]),(ii,jj,gg))
        out["independent"]={"ids":bank["ids"].tolist(),"eligible":int((np.abs(ref)>.01).sum()),"arms":{}}
        for k,v in labels.items():
            mask=(v!=0)&(np.abs(ref)>.01)
            out["independent"]["arms"][k]=[int(((v==np.sign(ref))&mask).sum()),int(mask.sum())]
    (HERE/f"image-slice-evidence-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["results"]["stable"]["unanimous"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    run(sys.argv[1])
