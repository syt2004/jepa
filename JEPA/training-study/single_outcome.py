"""Estimate the conditional action-effect gradient with one factual endpoint and one action draw."""
import json
import sys
import numpy as np
import torch
from useful_residual import systems,panels_for
from order_train import Corrected,order_scores
from motion_train import measure
from method_pilot import HERE,SEEDS,panel


def run(task,centered=False):
    x,a,ids,m=systems(task)
    head=m.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    def feat(h,ac):
        out=[]
        for z,u in zip(h.split(48),ac.split(48)):
            p=m.predictor(z,u)
            out.append(m.pred_proj.net[:-1](p.flatten(0,1)).reshape(len(z),z.shape[1],-1))
        return torch.cat(out)
    clean=feat(x[:,:3],a)
    mid=head(clean[:,1:2])
    h=torch.cat([x[:,:2],mid],1)
    log=feat(h,a)[:,-1]
    # No outcome or current action participates in the neighbor search.
    history=x[:,:3].flatten(1)
    distances=torch.cdist(history,history)
    episode=torch.arange(len(x))//3
    distances.masked_fill_(episode[:,None]==episode[None],torch.inf)
    nearest=distances.topk(16,largest=False).indices
    near=nearest[:,::2] if centered else nearest[:,:8]
    residual_neighbors=nearest[:,1::2]
    rng=torch.Generator().manual_seed(28173)
    random=((episode[:,None]+torch.randint(1,len(ids),(len(x),8),generator=rng))%len(ids))*3+torch.arange(len(x))[:,None]%3
    banks={}
    for key,ix in (("near",near),("random",random)):
        commands=torch.cat([a[:,None,:2].expand(-1,8,-1,-1),a[ix,2,None]],2).flatten(0,1)
        banks[key]=feat(h.repeat_interleave(8,0),commands)[:,-1].reshape(len(x),8,-1)
    panels=panels_for(task)
    pack={"train":ids.tolist(),"ids":{k:v["ids"].tolist() for k,v in panels.items()},"identity":{},"arms":{}}
    for tag,data in panels.items():
        if tag=="external":
            continue
        h0=torch.from_numpy(data["pre"])
        old=m.action_encoder(torch.from_numpy(data["prefix"]))
        acts=m.action_encoder(torch.from_numpy(data["branches"]))
        y=torch.from_numpy(data["end"]).double()
        n,k=y.shape[:2]
        previous=head(feat(h0[:,:2],old)[:,-1:])
        hx=torch.cat([h0[:,:2],previous],1).repeat_interleave(k,0)
        ac=torch.cat([old[:,None].expand(n,k,2,-1),acts[:,:,None]],2).flatten(0,1)
        phi=feat(hx,ac)[:,-1].reshape(n,k,-1)
        r=head(phi).double()-y
        ph=phi.double()-phi.double().mean(1,keepdim=True)
        rc=r-r.mean(1,keepdim=True)
        # Each example's exact conditional gradient w.r.t. the final layer is the covariance.
        # Compute inner products of rank-one matrices without storing 48 dense Jacobians.
        H=ph@ph.transpose(1,2)
        R=r@r.transpose(1,2)
        G=H*R
        truth=G.mean((1,2))
        direct=((H*(rc@rc.transpose(1,2))).mean((1,2)))
        torch.testing.assert_close(truth,direct,rtol=1e-8,atol=1e-8)
        # Also check the explicit matrix identity, including its sign, on every start.
        for hh,rr,cc in zip(ph,r,rc):
            expected=cc.T@hh/k
            averaged=rr.T@hh/k
            torch.testing.assert_close(averaged,expected,rtol=2e-8,atol=1e-8)
        corr=G.mean(2)/torch.sqrt((truth[:,None]*G.diagonal(dim1=1,dim2=2)).clamp_min(0)).clamp_min(1e-18)
        pack["identity"][tag]={"energy":truth.tolist(),"logged_cos":corr[:,0].tolist(),
                               "uniform_cos":corr.mean(1).tolist(),"logged_dot":G.mean(2)[:,0].tolist(),
                               "uniform_dot":G.mean((1,2)).tolist()}
        if centered:
            q=torch.cdist(h0.flatten(1),history).topk(8,largest=False).indices
            learned=(head(log)-x[:,3])[q].mean(1).double()
            extra={}
            for label,base in (("none",torch.zeros_like(learned)),("oracle",r.mean(1)),("logs",learned)):
                v=r-base[:,None]
                # Compare the single factual action's estimate against the exact six-action covariance.
                dot=(H*(v@rc.transpose(1,2))).mean(2)
                norms=H.diagonal(dim1=1,dim2=2)*v.square().sum(2)
                cosine=dot/(truth[:,None]*norms).clamp_min(1e-24).sqrt()
                extra[label]={"logged":cosine[:,0].tolist(),"all":cosine.mean(1).tolist(),
                              "variance":(norms.mean(1)-truth).tolist()}
            pack["identity"][tag]["control_variates"]=extra
    held=panel(task,HERE/f"fresh-{task}.npz")
    wrapper=Corrected(m,None,"native")
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+315)
        batches=[]
        for _ in range(48):
            eps=torch.randperm(len(ids),generator=gen)[:16]
            batches.append((3*eps+torch.randint(3,(16,),generator=gen),torch.randint(8,(16,),generator=gen)))
        modes=("two","mean8","both","factual_centered","wrong_center") if centered else ("two","near","random","wrong","double","mean8")
        for mode in modes:
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix,j in batches:
                pred=head(log[ix])
                r=pred-x[ix,3]
                loss=(head(clean[ix])-x[ix,1:]).square().mean()+r.square().mean()
                if mode=="double":
                    loss=loss+r.square().mean()
                elif mode!="two":
                    bank=banks["random" if mode=="random" else "near"]
                    alt=bank[ix].mean(1) if centered or mode=="mean8" else bank[ix,j]
                    err=r.detach().roll(1,0) if mode=="wrong" else r.detach()
                    if mode in ("both","factual_centered","wrong_center"):
                        with torch.no_grad():
                            ni=residual_neighbors[ix]
                            bias=(head(log[ni])-x[ni,3]).mean(1)
                            if mode=="wrong_center":
                                bias=bias.roll(1,0)
                            err=err-bias
                    response=pred if mode=="factual_centered" else pred-head(alt)
                    loss=loss+2*(err*response).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            head.requires_grad_(False)
            rec={"general":measure(wrapper,panels["primary"],held,task),"order":{}}
            for tag,src in panels.items():
                rec["order"][tag]=order_scores(m,wrapper,"native",src,tag,task)["scores"]["rollout"]
            pack["arms"].setdefault(mode,{})[str(seed)]=rec
    prefix="single-centered" if centered else "single-outcome"
    (HERE/f"{prefix}-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in (k for k in sys.argv[1:] if not k.startswith("--")):
        run(task,"--centered" in sys.argv)
