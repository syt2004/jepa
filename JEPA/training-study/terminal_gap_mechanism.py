"""Separate interpolation value, backward ownership, and downstream curvature."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import training_data
from method_pilot import HERE, model_for


def fields(model,z,raw,selected,mode):
    ac = model.action_encoder(raw)
    prefix = model.predict(z[:,:2],ac[:,:2])
    obs,mid = z[:,2],prefix[:,1]
    n = len(z)
    rr = torch.arange(n)
    w = .75
    def end(s,ix):
        return model.predict(torch.cat((z[ix,:2],s[:,None]),1),ac[ix])[:,-1]
    def sq(pred,y):
        return (pred-y).square().mean(1)
    if mode=="geometry":
        lo,hi,at = [end(s,rr).double() for s in (obs,mid,(1-w)*obs+w*mid)]
        bar = (1-w)*lo+w*hi
        target = z[:,3].double()
        geo = w*(1-w)*(hi-lo).square().mean(1)
        curvature = ((bar-at)*(bar+at-2*target)).mean(1)
        gap = (1-w)*sq(lo,target)+w*sq(hi,target)-sq(at,target)
        torch.testing.assert_close(gap,geo+curvature,atol=1e-12,rtol=1e-8)
        return [v.detach().tolist() for v in (gap,geo,curvature)]
    def augmented(proxy):
        s = torch.cat((proxy,obs[selected],mid[selected]))
        ix = torch.cat((rr,selected,selected))
        base,lo,hi = sq(end(s,ix),z[ix,3]).split((n,len(selected),len(selected)))
        return base.mean()+((1-w)*lo+w*hi-base[selected]).mean()
    if mode=="full":
        term = (1-w)*sq(end(obs,rr),z[:,3]).mean()+w*sq(end(mid,rr),z[:,3]).mean()
    elif mode=="choice":
        sel = torch.zeros(n,dtype=torch.bool)
        sel[selected] = True
        term = sq(end(torch.where(sel[:,None],mid,obs),rr),z[:,3]).mean()
    elif mode=="routed":
        # (1-w) teacher + w roll, with the earlier true-forward proxy for the roll alone.
        proxy = obs.detach()+(mid-mid.detach())
        # Teacher and proxy share their value; keep their correct derivative coefficients.
        weights = torch.ones(n)
        weights[selected] -= n/len(selected)
        coeff = (1-w)+w*weights
        state = obs+(w*weights/coeff)[:,None]*(proxy-obs)
        term = (coeff*sq(end(state,rr),z[:,3])).mean()+w*sq(end(mid[selected],selected),z[selected,3]).mean()
    else:
        value,credit = {"gap":(w,w),"half":(.5,.5),"wrong_credit":(w,.5),"obs_anchor":(0,w),
                        "pred_anchor":(1,w),"blend":(w,w)}[mode]
        bary = obs+value*(mid-obs)
        tangent = obs+credit*(mid-obs)
        proxy = bary.detach()+(tangent-tangent.detach())
        term = sq(end(proxy,rr),z[:,3]).mean() if mode=="blend" else augmented(proxy)
    return (prefix-z[:,1:3]).square().mean()*2/3+(4/3)*term


def examine(m,x,u,gen,modes):
    pars = [p for p in m.parameters() if p.requires_grad]
    rank = torch.randperm(len(x),generator=gen)
    def gradient(mode,subset):
        g = torch.autograd.grad(fields(m,x,u,subset,mode),pars)
        return torch.cat([v.reshape(-1) for v in g])
    ref = gradient("full",rank)
    row = {"geometry":fields(m,x,u,rank,"geometry"),"errors":{},"norm2":float(ref.square().sum())}
    for mode in modes:
        groups = rank.reshape(8,2)
        if mode in ("choice","routed"):
            groups = rank.reshape(4,4)
        if mode=="blend":
            groups = groups[:1]
        e,avg = [],torch.zeros_like(ref)
        for sub in groups:
            if mode=="choice":
                sub = rank[~torch.isin(rank,sub)]
            g = gradient(mode,sub)
            e.append(float((g-ref).square().sum()))
            avg += g/len(groups)
        if mode!="blend":
            assert float((avg-ref).norm()/ref.norm())<4e-5
        row["errors"][mode] = np.mean(e)
    return row


def native(task):
    ids,z,u = training_data(task,set())
    m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    for mod in (m.predictor,m.pred_proj,m.action_encoder):
        mod.requires_grad_(True)
    rows = []
    for seed in (2141,3181,6271):
        gen = torch.Generator().manual_seed(seed)
        ix = torch.randperm(len(z),generator=gen)[:16]
        t = torch.randint(3,(16,1),generator=gen)+torch.arange(4)
        row = examine(m,z[ix[:,None],t],u[ix[:,None],t[:,:3]],gen,
                      ("choice","routed","gap","obs_anchor","pred_anchor","half","wrong_credit","blend"))
        row["ids"] = ids[ix].tolist()
        rows.append(row)
    (HERE/f"terminal-gap-mechanism-{task}.json").write_text(json.dumps(rows,allow_nan=False))


def sadl(task,models):
    from sadl_transport import images
    x,raw,ids = images(task)
    rank = np.random.default_rng(61297).permutation(len(ids))[:48]
    stats = json.loads((HERE/f"sadl-scale-{'tworoom' if task=='tworooms' else task}.json").read_bytes())
    a = torch.tensor((raw[rank]-stats["mean"])/stats["std"],dtype=torch.float32).reshape(len(rank),5,-1)[:,:3]
    result = {}
    for seed,m in models.items():
        with torch.no_grad():
            codes = []
            for ix in np.array_split(rank,12):
                px = torch.from_numpy(x[ix,:4]).permute(0,1,4,2,3).float()/255
                px = (px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
                codes.append(m.encode({"pixels":px})["emb"])
        z = torch.cat(codes)
        result[seed] = []
        for group,ix in enumerate(torch.arange(len(z)).chunk(3)):
            gen = torch.Generator().manual_seed(337+group)
            result[seed].append(examine(m,z[ix],a[ix],gen,("choice","routed","gap","blend")))
    (HERE/f"terminal-gap-sadl-{task}.json").write_text(json.dumps({"ids":ids[rank].tolist(),"seeds":result},allow_nan=False))
    print(task,{k:round(sum(v["errors"]["gap"] for v in r)/sum(v["errors"]["choice"] for v in r),3)
                for k,r in result.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    models = {}
    if "--sadl" in sys.argv:
        from sadl_transport import load,source
        src = source()
        for seed in (3072,3073,3074):
            m = load(seed,src)
            for mod in (m.shared_core,m.predictor,m.action_encoder,m.pred_proj):
                mod.requires_grad_(True)
            models[seed] = m
    for t in (n for n in sys.argv[1:] if not n.startswith("--")):
        if models:
            sadl(t,models)
        else:
            native(t)
