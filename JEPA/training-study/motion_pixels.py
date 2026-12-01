"""Test learned visual action effects with independent, real branch images after end-to-end training."""
import json
import sys
import time

import numpy as np
import torch
from choice_pixels import prepare,images,new_model,evaluate,SIGReg
from method_pilot import HERE
from motion_train import choose


@torch.no_grad()
def branch_scores(m,task,training,aligned=False,radial_head=None):
    independent=task=="tworooms"
    name="segment-validation-branches" if independent else "choice-branches"
    data_path=HERE/f"{name}-{task}.npz"
    rgb_path=HERE/f"motion-rgb-{'new-' if independent else ''}{task}.npz"
    if aligned:
        assert task=="reacher"
        data_path=HERE/"aligned-actions-external-reacher.npz"
        rgb_path=HERE/"reacher-aligned-fork-rgb.npz"
        with np.load(HERE/"reacher-appearance-field.npz") as f:
            training=np.union1d(training,f["fit"])
    with np.load(data_path) as d, np.load(rgb_path) as rgb:
        np.testing.assert_array_equal(d["ids"],rgb["ids"])
        keep=~np.isin(d["ids"],training)
        states,ends=(torch.from_numpy(rgb[k][keep]) for k in ("pre","end"))
        control,commands=(torch.from_numpy(d[k][keep]) for k in ("prefix","branches"))
        dist,ids=d["dist"][keep],d["ids"][keep]
        if aligned:
            ends,commands,dist=ends[:,1:],commands[:,1:],dist[:,1:,1:]
    m.eval()
    def encode(raw):
        return torch.cat([m.encode({"pixels":images(x)})["emb"] for x in raw.split(2)]).double()
    z,y=encode(states),encode(ends)
    a,b=m.action_encoder(control),m.action_encoder(commands)
    n,k=y.shape[:2]
    mid=m.predict(z[:,:2].float(),a)[:,-1:]
    ctx=torch.cat([z[:,:2].float(),mid],1)[:,None].expand(n,k,3,-1).flatten(0,1)
    act=torch.cat([a[:,None].expand(n,k,2,-1),b[:,:,None]],2).flatten(0,1)
    forecast=torch.cat([m.predict(h,ac)[:,-1] for h,ac in zip(ctx.split(48),act.split(48))]).reshape_as(y).double()
    def regret(end):
        cost=(end[:,:,None]-y[:,None]).square().mean(-1).numpy()
        got,best=choose(cost,dist,True)
        return (got-best).mean(1).tolist()
    variation=y-y.mean(1,keepdim=True)
    response=forecast-forecast.mean(1,keepdim=True)
    extra={}
    if radial_head is not None:
        from action_moment import collect
        feat=collect(m,ctx,act)
        correction=radial_head(feat.float()).double().reshape(n,k,1)
        cost=(forecast[:,:,None]-y[:,None]).square().mean(-1)+correction
        got,best=choose(cost.numpy(),dist,True)
        extra["radial_regret"]=(got-best).mean(1).tolist()
    return {"ids":ids.tolist(),"regret":regret(forecast),"true_images_regret":regret(y),**extra,
            "effect_error":(response-variation).square().sum((1,2)).tolist(),
            "effect_energy":variation.square().sum((1,2)).tolist(),
            "response_energy":response.square().sum((1,2)).tolist(),"cross":(response*variation).sum((1,2)).tolist(),
            "state_energy":(z[:,2]-z[:,2].mean(0)).square().sum(1).tolist()}


@torch.no_grad()
def order_pixels(m,task,training):
    tag="repeat"
    with np.load(HERE/f"order-rgb-{tag}-{task}.npz") as rgb,np.load(HERE/f"order-{tag}-{task}.npz") as f,np.load(HERE/f"segment-validation-branches-{task}.npz") as branches:
        ids=rgb["ids"]
        np.testing.assert_array_equal(ids,f["ids"])
        np.testing.assert_array_equal(ids,branches["ids"])
        assert not set(ids)&set(training)
        def encode(k):
            v=torch.from_numpy(rgb[k])
            return torch.cat([m.encode({"pixels":images(p)})["emb"] for p in v.split(2)])
        pre,mid,target=map(encode,("pre","middle","end"))
        actions=torch.from_numpy(f["actions"])
        old=torch.from_numpy(branches["prefix"])[:,-1:]
        distance=f["distance"]
    outs={"rollout":[],"observed":[]}
    start=pre[:,1:]
    for j in (0,1):
        a,b=actions[:,j:j+1],actions[:,1-j:2-j]
        first=torch.cat([old,a],1)
        last=m.action_encoder(torch.cat([first,b],1))
        pred=m.predict(start,m.action_encoder(first))[:,-1:]
        for key,center in (("rollout",pred),("observed",mid[:,j:j+1])):
            outs[key].append(m.predict(torch.cat([start,center],1),last)[:,-1])
    truth=(target[:,0]-target[:,1]).double()
    result={"ids":ids.tolist(),"energy":truth.square().sum(-1).tolist()}
    for key,(left,right) in outs.items():
        delta=(left-right).double()
        cost=(torch.stack([left,right],1)[:,:,None]-target[:,None]).double().square().mean(-1).numpy()
        physical=np.zeros_like(cost)
        physical[:,0,1]=physical[:,1,0]=distance
        picked,_=choose(cost,physical)
        result[key]={"error":(delta-truth).square().sum(-1).tolist(),"distance":picked.mean(1).tolist()}
    return result


def run(task,seed,steps,modes):
    raw,u,alternatives,ids=prepare(task)
    for mode in modes:
        path=HERE/f"motion-pixel-{task}-{seed}-{steps}-{mode}.json"
        if path.exists():
            continue
        arch=mode.split("_ro")[0].removesuffix("_next")
        if mode.startswith(("prefix-", "cross-", "order-", "spectrum-", "reflect-")):
            arch="native"
        if arch=="zero":
            arch="zero_head"
        torch.manual_seed(seed)
        m=new_model(u.shape[-1],arch)
        sig=SIGReg()
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=5e-5,weight_decay=.001)
        sampler=torch.Generator().manual_seed(seed+315)
        tick=time.perf_counter()
        if mode.startswith("spectrum-"):
            from useful_residual import OnlineSpectrum
            spectrum=OnlineSpectrum()
        for step in range(steps):
            batch=torch.randperm(64,generator=sampler)[:8]
            t=torch.randint(3,(8,1),generator=sampler)+torch.arange(4)
            m.train()
            torch.manual_seed(seed*1009+step)
            enc=m.encode({"pixels":images(raw[batch[:,None],t]),"action":u[batch[:,None],t[:,:3]]})
            z,a=enc["emb"],enc["act_emb"]
            previous,target=z[:,:3],z[:,1:]
            pred=m.predict(previous,a)
            if mode.endswith("_ro"):
                # The identity path forwards the state, but cannot train the encoder to hide movement.
                residual=(pred-previous)-(target-previous).detach()
            else:
                residual=pred-(target.detach() if mode.endswith("_next") else target)
            sig_value=sig(z.transpose(0,1))
            loss=residual.square().mean()+.09*sig_value
            if mode.startswith("reflect-"):
                from reflected_targets import reflected_loss
                m.predictor.eval()
                m.pred_proj.eval()
                loss=loss+reflected_loss(m.predict,z,a,mode.removeprefix("reflect-"))
            if mode.startswith("prefix-"):
                from branch_anchor import prefix_loss
                m.predictor.eval()
                m.pred_proj.eval()
                loss=loss+prefix_loss(m.predict,z,a,a[:,2].roll(1,0),mode.removeprefix("prefix-"))
            if mode.startswith("cross-"):
                from crossed_logs import pixel_loss
                m.predictor.eval()
                m.pred_proj.eval()
                loss=loss+pixel_loss(m.predict,z,a,mode.removeprefix("cross-"))
            if mode.startswith("order-"):
                from order_loss import order_objective
                m.predictor.eval()
                m.pred_proj.eval()
                loss=loss+order_objective(m.predict,z,a,u[batch[:,None],t[:,:3]],mode.removeprefix("order-"))
            if mode.startswith("spectrum-"):
                m.predictor.eval()
                m.pred_proj.eval()
                loss=spectrum.loss(m.predict,z,a,pred,mode.removeprefix("spectrum-"))+.09*sig_value
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        ordinary=evaluate(m,raw,u,alternatives)
        branch=branch_scores(m,task,ids[:64])
        pack={"train":ids[:64].tolist(),"test":ids[64:96].tolist(),"plans":ids[96:].tolist(),
              "scores":ordinary,"branch":branch,"seconds":time.perf_counter()-tick}
        if mode.startswith(("order-","spectrum-")):
            pack["order"]=order_pixels(m,task,ids[:64])
        if mode.startswith("spectrum-"):
            pack["ranks"]=spectrum.ranks
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(pack,allow_nan=False))
        temp.replace(path)
        print(task,seed,mode,round(pack["seconds"],1),flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
