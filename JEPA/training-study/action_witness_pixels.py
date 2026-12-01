"""Short, paired training of the correction revealed by one alternative final action."""
import json
import sys

import numpy as np
import torch

from action_witness import remove_direction,contrasts
from channel_reference import prepare
from elapsed_action_pilot import assess
from method_pilot import HERE
from prefix_comparisons import equivalent,predict_three
from protected_pixels import SIGReg,images,make_model,resize


@torch.no_grad()
def witness(model,z,u,wrong=False):
    # Fix the factual and alternative suffix while exchanging only the past for the placebo.
    donor=u.roll(1,0)[:,-1:]
    prefix=u[:,:2]
    ctx=z[:,:3]
    if wrong:
        prefix,ctx=prefix.roll(-1,0),ctx.roll(-1,0)
    acts=torch.cat((torch.cat((prefix,u[:,-1:]),1),torch.cat((prefix,donor),1)))
    was_training=model.training
    model.eval()
    p=model.predict(torch.cat((ctx,ctx)),model.action_encoder(acts))[:,-1].double()
    model.train(was_training)
    a,b=p.chunk(2)
    return b-a


@torch.no_grad()
def targets(pred,y,edge,mode):
    base=(equivalent(pred.double(),y.double(),"exact")[0]-y.double())[:,0]
    v=remove_direction(base,edge,y.double())
    if mode=="length":
        v=torch.nn.functional.normalize(base)*v.norm(dim=1,keepdim=True)
    elif mode=="prefix":
        v=base
    elif mode=="ordinary":
        v=torch.zeros_like(base)
    return y+v[:,None].to(y)


@torch.no_grad()
def maturity(model,bank,middle):
    """Latent codes and outcome labels at the same checkpoint. Keep the image encoder paired."""
    h,first,choices,goal,_=bank
    def encode(px):
        shape=px.shape[:2]
        q=images(px).flatten(0,1)
        return torch.cat([model.encode({"pixels":v[:,None]})["emb"][:,0] for v in q.split(48)]).reshape(*shape,-1)
    model.eval()
    start=encode(h)
    mid=encode(middle[:,None])
    truth=encode(goal)
    n,k=truth.shape[:2]
    predicted_mid=model.predict(start,model.action_encoder(first))[:,-1:]
    def endpoints(m):
        ctx=torch.cat((start,m),1).repeat_interleave(k,0)
        commands=torch.cat((first.repeat_interleave(k,0),choices.repeat(n,1)[:,None]),1)
        return model.predict(ctx,model.action_encoder(commands))[:,-1].reshape(n,k,-1).double()
    rolled= endpoints(predicted_mid)
    seen=endpoints(mid)
    y=torch.cat((mid,truth[:,:1]),1).double()
    p=torch.cat((predicted_mid,rolled[:,:1]),1).double()
    v=(equivalent(p,y,"exact")[0]-y)[:,0]
    actual=contrasts(v,truth[:,1:].double())
    target=actual.square().sum(1)
    result={"target":target.tolist()}
    for name,q in (("own",seen),("wrong",seen.roll(1,0))):
        proxy=contrasts(v,q[:,1:])
        result[name]=(target-(actual-proxy).square().sum(1)).tolist()
    model.train()
    return result


def run(task,confirm=False,head=False):
    if head:
        from action_interaction import shared
        from forecast_rotation import training_data,branch
        from method_pilot import model_for
        from prefix_comparisons import report
        held,h,pre,opts,goals,dist=shared(task)
        ids,x,u=training_data(task,set(held))
        selection=np.random.default_rng(729).permutation(len(ids))[:64]
        ids,x,u=ids[selection],x[selection],u[selection]
        m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
        head_module=m.pred_proj.net[-1].requires_grad_(True)
        params=list(head_module.parameters())
        original=[p.detach().clone() for p in params]
        seeds=(1769,3517,7121)
    else:
        px,u,ids,held,bank=prepare(task)
        x=resize(px[:64])
        del px
        seeds=(1297,2197,3527)
        if confirm:
            from action_frame_coordinates import run as render
            held,start,middle,goal,cmd,dist=render(task,True,set(ids)|set(held),return_images=True)
            cmd=torch.from_numpy(cmd)
            torch.testing.assert_close(cmd[:,:,0],cmd[:,:1,0].expand_as(cmd[:,:,0]))
            torch.testing.assert_close(cmd[:,:,1],cmd[:1,:,1].expand_as(cmd[:,:,1]))
            bank=(resize(torch.from_numpy(start)[:,None]),cmd[:,0,:1],cmd[0,:,1],
                  resize(torch.from_numpy(goal)),torch.from_numpy(dist))
            middle=resize(torch.from_numpy(middle))
            seeds=(3461,5507,8627)
        ids=ids[:64]
    modes=("own","length","wrong","prefix","ordinary")
    reg=SIGReg(num_proj=128)
    result={m:[] for m in modes}
    stages=[]
    for seed in seeds:
        for mode in modes:
            torch.manual_seed(seed)
            if head:
                with torch.no_grad():
                    for p,s in zip(params,original):
                        p.copy_(s)
            else:
                m=make_model(u.shape[-1]).train()
                params=list(m.parameters())
            opt=torch.optim.AdamW(params,lr=2e-5 if head else 4e-4,weight_decay=.001)
            gen=torch.Generator().manual_seed(seed if head else seed+51)
            age={}
            for j in range(24 if head else 48):
                if confirm and not head and mode=="ordinary" and j in (0,12,24):
                    age[str(j)]=maturity(m,bank,middle)
                ix=torch.randperm(64,generator=gen)[:16]
                ti=torch.randint(3,(16,1),generator=gen)+torch.arange(4)
                raw=u[ix[:,None],ti[:,:3]]
                z=x[ix[:,None],ti] if head else m.encode({"pixels":images(x[ix[:,None],ti])})["emb"]
                y=z[:,1:].detach()
                factual=m.predict(z[:,:3],m.action_encoder(raw))
                pred=predict_three(m,z,raw)
                edge=witness(m,z,raw,mode=="wrong")
                target=targets(pred,y,edge,mode)
                loss=(factual-z[:,1:]).square().mean()+(pred-target).square().mean()
                if not head:
                    torch.manual_seed(seed*251+j)
                    loss=loss+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                if head:
                    mid=m.predict(h[:,:2],m.action_encoder(pre))[:,-1]
                    score=report(branch(m,h,pre,opts,mid),goals,dist)
                else:
                    score=assess(m,bank)
            result[mode].append(score)
            if confirm and not head and mode=="ordinary":
                age["48"]=maturity(m,bank,middle)
                stages.append(age)
    name="head" if head else "confirm" if confirm else "pixels"
    out=dict(train=list(map(int,ids)),held=list(map(int,held)),seeds=seeds,rows=result,stages=stages)
    (HERE/f"action-witness-{name}-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,name,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in (v for v in sys.argv[1:] if not v.startswith("--")):
        run(t,"--confirm" in sys.argv,"--head" in sys.argv)
