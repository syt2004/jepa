"""Infer one upstream perturbation from a single factual endpoint and replay it for other actions."""
import json
import sys
import torch
import numpy as np
from torch.nn import functional as F
from method_pilot import HERE,model_for
from motion_train import choose


def state_step(read,z,actual):
    # One steepest-descent direction, a finite secant estimate of its best step,
    # and a finite forward check. No second derivatives or downstream branch labels.
    with torch.enable_grad():
        src=z.detach().requires_grad_()
        pred=read(src)
        r=(actual-pred).detach()
        grad,=torch.autograd.grad((pred*r).sum(),src)
    with torch.no_grad():
        unit=F.normalize(grad,dim=-1,eps=1e-12)
        rad=r.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        slope=(read(z+rad*unit)-pred.detach())/rad
        step=((r*slope).sum(-1,keepdim=True)/slope.square().sum(-1,keepdim=True).clamp_min(1e-12)).clamp_min(0)
        step=torch.minimum(step,rad)
        # Choose among fixed fractions including zero on the observed branch alone.
        trial=torch.stack([z+fraction*step*unit for fraction in (1.,.5,.25,0.)])
        errors=torch.stack([(read(q)-actual).square().sum(-1) for q in trial])
        return (trial[errors.argmin(0),torch.arange(len(z))]-z).detach()


def run(task):
    with np.load(HERE/f"choice-branches-{task}.npz") as f,np.load(HERE/f"motion-follow-{task}.npz") as after:
        np.testing.assert_array_equal(f["ids"],after["ids"])
        pre,x,prefix,act=[torch.from_numpy(f[k]) for k in ("pre","end","prefix","branches")]
        y,c=torch.from_numpy(after["end"]),torch.from_numpy(after["action"])
        dist0,dist1=f["dist"],after["dist"]
        ids=f["ids"].tolist()
    m=model_for(task,act.shape[-1]//5).eval().requires_grad_(False)
    n,k=x.shape[:2]
    first=m.action_encoder(torch.cat([prefix[:,None].expand(n,k,2,-1),act[:,:,None]],2).flatten(0,1)).reshape(n,k,3,-1)
    common=m.action_encoder(torch.cat([prefix[:,None,-1:].expand(n,k,1,-1),act[:,:,None],c[:,None].expand(n,k,1,-1)],2).flatten(0,1))
    def fork(z):
        h=torch.cat([pre[:,:2],z[:,None]],1)[:,None].expand(n,k,3,-1).flatten(0,1)
        return torch.cat([m.predict(v,a)[:,-1] for v,a in zip(h.split(48),first.flatten(0,1).split(48))]).reshape_as(x)
    def read(z):
        return m.predict(torch.cat([pre[:,:2],z[:,None]],1),first[:,0])[:,-1]
    def follow(mid):
        h=torch.cat([pre[:,None,1:].expand(n,k,2,-1),mid[:,:,None]],2).flatten(0,1)
        return torch.cat([m.predict(v,a)[:,-1] for v,a in zip(h.split(48),common.split(48))]).reshape_as(y)
    with torch.no_grad():
        real=pre[:,2]
        imagined=m.predict(pre[:,:2],m.action_encoder(prefix))[:,-1]
        teacher=fork(real)
    rows={}
    for start,z in (("imagined",imagined),("observed",real)):
        with torch.no_grad():
            raw=fork(z)
        for source,anchor in (("data",x[:,0]),("model",teacher[:,0])):
            if start=="observed" and source=="model":
                continue
            delta=state_step(read,z,anchor)
            with torch.no_grad():
                shifted=fork(z+delta)
                correction=anchor[:,None]-raw[:,:1]
                add=raw+correction
                transported=shifted+(anchor[:,None]-shifted[:,:1])
                # Reassign the transported change across nonfactual actions while preserving its distribution.
                deformation=transported-add
                permuted=add+torch.cat([deformation[:,:1],deformation[:,1:].roll(1,1)],1)
                wrong=F.normalize(delta.roll(1,0),dim=1)*delta.norm(dim=1,keepdim=True)
                wrong_out=fork(z+wrong)
                wrong_out=wrong_out+anchor[:,None]-wrong_out[:,:1]
                group={"raw":raw,"add":add,"transport":transported,"mispaired":permuted,"wrong_state":wrong_out,
                       "true_prefix":teacher,"true_branch":x}
                measures={}
                for key,value in group.items():
                    if key in ("transport","mispaired","add","wrong_state"):
                        torch.testing.assert_close(value[:,0],anchor,atol=2e-6,rtol=1e-4)
                    for horizon,out,target,ds in (("fork",value,x,dist0),("common",follow(value),y,dist1)):
                        # Score only the five alternatives the inference never saw.
                        o,t=out[:,1:].double(),target[:,1:].double()
                        err=o-t
                        center=lambda b:b-b.mean(1,keepdim=True)
                        cost=(o[:,:,None]-t[:,None]).square().mean(-1).numpy()
                        loss,best=choose(cost,ds[:,1:,1:],True)
                        measures[key+"_"+horizon]=dict(mse=err.square().mean((1,2)).tolist(),effect=center(err).square().sum((1,2)).tolist(),
                              energy=center(t).square().sum((1,2)).tolist(),regret=(loss-best).mean(1).tolist())
                rows[start+"_"+source]={"scores":measures,"factual_before":(raw[:,0]-anchor).square().mean(1).tolist(),
                     "factual_after":(shifted[:,0]-anchor).square().mean(1).tolist(),"step":delta.norm(dim=1).tolist(),
                     "alignment":F.cosine_similarity(delta,real-z).tolist()}
    (HERE/f"branch-preimage-{task}.json").write_text(json.dumps({"ids":ids,"rows":rows},allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
