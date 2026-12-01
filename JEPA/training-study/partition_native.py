"""Teach a native LeWM middle prediction to preserve action contrasts across two causal cuts."""
import copy
import json
import sys
import torch
import torch.nn.functional as F
from log_displacement import views,test
from method_pilot import HERE
from trace_offset import assemble


def stretched(u):
    # Midpoints of five equal bins, sampled from this control segment, in their original order.
    length=u.shape[1]
    ix=torch.arange(5,device=u.device).mul(2).add(1).mul(length).div(10,rounding_mode="floor")
    return u[:,ix].flatten(1)


def divided_middle(model,h,raw,cut):
    controls=raw[:,1].reshape(len(h),5,-1)
    first,last=stretched(controls[:,:cut]),stretched(controls[:,cut:])
    prior=torch.stack([raw[:,0],first],1)
    partial=model.predict(h,model.action_encoder(prior))[:,-1]
    partial=h[:,-1]+(cut/5)*(partial-h[:,-1])
    ctx=torch.cat([h,partial[:,None]],1)
    pred=model.predict(ctx,model.action_encoder(torch.cat([prior,last[:,None]],1)))[:,-1]
    return partial+((5-cut)/5)*(pred-partial)


def effects(model,h,mid,actions):
    n,k=actions.shape[:2]
    ctx=torch.cat([h,mid[:,None]],1).repeat_interleave(k,0)
    raw=actions.flatten(0,1)
    q=model.predict(ctx,model.action_encoder(raw))[:,-1].reshape(n,k,-1)
    return q


@torch.no_grad()
def geometry(model,case):
    _,pre,prefix,acts,end,_=case
    n,k=acts.shape[:2]
    all_commands=torch.cat([prefix[:,None].expand(n,k,2,-1),acts[:,:,None]],2)
    h=pre[:,:2]
    full=model.predict(h,model.action_encoder(prefix))[:,-1]
    coeff=lambda q:q-q.mean(1,keepdim=True)
    q=coeff(effects(model,h,full,all_commands)).double()
    actual=coeff(end.double())
    out={"true_energy":actual.square().mean((1,2)).tolist(),"energy":q.square().mean((1,2)).tolist(),
         "error":(q-actual).square().mean((1,2)).tolist()}
    for label,middle in (("image",pre[:,2]),("held_cut",divided_middle(model,h,prefix,1))):
        p=coeff(effects(model,h,middle,all_commands)).double()
        out[label+"_disagreement"]=(p-q).square().mean((1,2)).tolist()
        out[label+"_error"]=(p-actual).square().mean((1,2)).tolist()
        out[label+"_middle_mse"]=(middle-pre[:,2]).square().mean(-1).tolist()
    out["native_middle_mse"]=(full-pre[:,2]).square().mean(-1).tolist()
    return out


def run(task):
    m,x,u,ids,*_=assemble(task)
    sets,plan=views(task,ids)
    layer=m.pred_proj.net[-1]
    initial=copy.deepcopy(layer.state_dict())
    out={"ids":{k:v[0] for k,v in sets.items()},"plans":plan[3],"seeds":{},
         "native":geometry(m,sets["natural"])}
    groups=torch.arange(len(ids)*3).reshape(-1,3)
    for seed in (117,941):
        rng=torch.Generator().manual_seed(seed)
        tr=torch.randperm(len(ids),generator=rng)[:80]
        fit=groups[tr].flatten()
        z=x[fit]
        raw=u[fit]
        batches=[torch.randperm(len(fit),generator=rng)[:16] for _ in range(48)]
        row={"train":ids[tr].tolist(),"arms":{}}
        for mode in ("two","partition","observation","wrong","vector","endpoint"):
            layer.load_state_dict(initial)
            layer.requires_grad_(True)
            opt=torch.optim.AdamW(layer.parameters(),lr=3e-5,weight_decay=.001)
            for j,b in enumerate(batches):
                h=z[b]
                a=raw[b]
                ac=m.action_encoder(a)
                mid=m.predict(h[:,:2],ac[:,:2])[:,-1]
                menu=torch.stack((a,torch.cat([a[:,:2],a[:,2:].roll(1,0)],1)),1)
                q=effects(m,h[:,:2],mid,menu)
                direct=m.predict(h[:,:3],ac)
                ordinary=(direct-h[:,1:]).square().mean()+(q[:,0]-h[:,3]).square().mean()
                with torch.no_grad():
                    split=divided_middle(m,h[:,:2],a,2+j%2)
                    other=effects(m,h[:,:2],split,menu)
                    teacher=effects(m,h[:,:2],h[:,2],menu)
                loss=ordinary
                if mode!="two":
                    p=q[:,0]-q[:,1]
                    target=teacher if mode=="observation" else other
                    v=target[:,0]-target[:,1]
                    if mode=="wrong":
                        v=v.roll(1,0)
                    if mode=="vector":
                        aux=(p-v).square().mean()
                    elif mode=="endpoint":
                        aux=(q[:,0]-target[:,0]).square().mean()
                    else:
                        aux=(1-F.cosine_similarity(p,v,dim=-1,eps=1e-9)).mean()
                    # The extra derivative updates only the producer of the middle state.
                    adj=torch.autograd.grad(aux,mid,retain_graph=True)[0].detach()
                    orig=(mid.detach()-h[:,2])*(2/mid.numel())
                    loss=loss+(mid*adj*(.25*orig.norm()/adj.norm().clamp_min(1e-20))).sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            layer.requires_grad_(False)
            rec=test(m,m.predict,sets,plan)
            rec["geometry"]=geometry(m,sets["natural"])
            row["arms"][mode]=rec
        out["seeds"][str(seed)]=row
        layer.load_state_dict(initial)
        (HERE/f"partition-native-{task}.json").write_text(json.dumps(out,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
