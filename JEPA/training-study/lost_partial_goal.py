"""Train an upstream prediction only on achieved scalar goals lost after replacing its middle frame."""
import copy
import json
import sys
import torch
import torch.nn.functional as F
from method_pilot import HERE
from log_displacement import views,test
from trace_offset import assemble


def terminal(model,ctx,ac,stop_weights=False):
    f=model.predictor(ctx,ac)[:,-1]
    h=model.pred_proj.net[:-1](f)
    layer=model.pred_proj.net[-1]
    if stop_weights:
        return F.linear(h,layer.weight.detach(),layer.bias.detach())
    return layer(h)


def run(task):
    model,x,u,ids,*_=assemble(task)
    sets,plans=views(task,ids)
    initial=copy.deepcopy(model.pred_proj.net[-1].state_dict())
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    layer=model.pred_proj.net[-1]
    out={"ids":{k:v[0] for k,v in sets.items()},"plan_ids":plans[3],"seeds":{}}
    for seed in (117,941):
        gen=torch.Generator().manual_seed(seed)
        perm=torch.randperm(len(ids),generator=gen)
        fit=groups[perm[:80]].flatten()
        z=x[fit]
        raw=u[fit]
        ac=model.action_encoder(raw).detach()
        units=[]
        for support in (z[120:],z[:120]):
            sample=torch.randperm(len(support),generator=gen)[:64]
            units.append(F.normalize((support[:,3]-support[:,1])[sample],dim=-1))
        unit=torch.stack(units)[(torch.arange(len(z))>=120).long()]
        batches=[torch.randperm(len(z),generator=gen)[:16] for _ in range(48)]
        alts=[]
        for j in (1,3,7,13,21):
            donor=raw[:,2].reshape(80,3,-1).roll(j,0).reshape(len(z),-1)
            alts.append(model.action_encoder(torch.cat([raw[:,:2],donor[:,None]],1)).detach())
        alternatives=torch.stack(alts,1)
        def residual(p,goal,v):
            return (v@(p-goal)[:,:,None]).squeeze(-1)
        @torch.no_grad()
        def bound(ctx,goal,actions,v):
            b,k,n,d=actions.shape
            states=ctx[:,None].expand(-1,k,-1,-1).reshape(b*k,*ctx.shape[1:])
            q=terminal(model,states,actions.reshape(b*k,n,d)).reshape(b,k,-1)
            return ((q-goal[:,None])@v.transpose(1,2)).abs().amin(1)
        row={"train":ids[perm[:80]].tolist(),"arms":{}}
        for mode in ("two","lost","swap","all","direction"):
            layer.load_state_dict(initial)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=3e-5,weight_decay=.001)
            counts=torch.zeros(4,dtype=torch.long)
            for ix in batches:
                h=z[ix]
                a=ac[ix]
                v=unit[ix]
                ctrl=alternatives[ix]
                direct=model.predict(h[:,:3],a)
                mid=model.predict(h[:,:2],a[:,:2])[:,-1:]
                imagined=torch.cat((h[:,:2],mid),1)
                last=terminal(model,imagined,a)
                ordinary=(direct-h[:,1:]).square().mean()+(last-h[:,3]).square().mean()
                # Same original predictions and counterfactual menus in every arm at initialization.
                with torch.no_grad():
                    clean=terminal(model,h[:,:3],a)
                    b0=bound(h[:,:3],h[:,3],ctrl,v)
                    b1=bound(imagined.detach(),h[:,3],ctrl,v)
                    e0=residual(clean,h[:,3],v).abs()
                    e1=residual(last,h[:,3],v).abs()
                    gate=e0<=b0
                    fail=e1>b1
                    counts+=torch.tensor([gate.numel(),int(gate.sum()),int(fail.sum()),int((gate&fail).sum())])
                if mode=="two":
                    loss=ordinary
                else:
                    # Stop parameter gradients on this downstream read, keep the gradient to mid.
                    p=terminal(model,imagined,a,True)
                    e=residual(p,h[:,3],v)
                    violation=(e.abs()-b1).clamp_min(0).square()
                    if mode=="lost":
                        aux=(gate*violation).mean()
                    elif mode=="swap":
                        aux=(gate.roll(1,1)*violation).mean()
                    elif mode=="all":
                        aux=violation.mean()
                    else:
                        aux=e.square().mean()
                    adj=torch.autograd.grad(aux,mid,retain_graph=True)[0].detach()
                    ref=(mid.detach()-h[:,2:3])*(2/mid.numel())
                    adj=adj*(ref.norm()/adj.norm().clamp_min(1e-20))
                    loss=ordinary+(mid*adj).sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            layer.requires_grad_(False)
            dest=test(model,model.predict,sets,plans)
            dest["counts"]=counts.tolist()
            row["arms"][mode]=dest
        layer.load_state_dict(initial)
        out["seeds"][str(seed)]=row
        (HERE/f"lost-partial-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
