"""Fit a shared readout on factual transitions and test on other episodes in the same batch."""
import json
import sys
import numpy as np
import torch
from choice_pixels import images,new_model,prepare,SIGReg
from method_pilot import HERE
from motion_train import choose
from witness_switch import pair_metrics


def hidden(m,z,a):
    f=m.predictor(z,a)
    return m.pred_proj.net[:-1](f.flatten(0,1)).reshape(*f.shape[:2],-1)


def solve(keys,values):
    keys,values=keys.flatten(0,1).double(),values.flatten(0,1).double()
    center=keys.mean(0)
    avg=values.mean(0)
    x=keys-center
    gram=x@x.T
    reg=.1*gram.diagonal().mean().clamp_min(1e-16)
    coef=x.T@torch.linalg.solve(gram+reg*torch.eye(len(x),device=x.device,dtype=x.dtype),values-avg)
    return coef.float(),(avg-center@coef).float()


def read(mode,w,b,z,f):
    q=f@w+b
    return q+z if mode=="motion" else q


def window_loss(m,z,a,mode):
    # Each query episode is held out of the solve. All samples have four frames.
    f=hidden(m,z[:,:3],a)
    value=z[:,1:]-z[:,:3] if mode=="motion" else z[:,1:]
    losses=[]
    for support,query in ((slice(0,4),slice(4,8)),(slice(4,8),slice(0,4))):
        w,b=solve(f[support],value[support].detach())
        h=z[query,:3]
        direct=read(mode,w,b,h,f[query])
        losses.append((direct-z[query,1:]).square().mean())
        context=torch.cat((h[:,:2],direct[:,1:2]),1)
        last=read(mode,w,b,context,hidden(m,context,a[query]))[:,-1]
        losses.append((last-z[query,3]).square().mean())
    return sum(losses)/2


@torch.no_grad()
def encode(m,raw):
    return torch.cat([m.encode({"pixels":images(x)})["emb"] for x in raw.split(2)])


def readouts(m,z,u):
    H=[]; motion=[]; endpoint=[]
    for j in range(3):
        h=z[:,j:j+3]
        nxt=z[:,j+1:j+4]
        H.append(hidden(m,h,m.action_encoder(u[:,j:j+3])))
        motion.append(nxt-h)
        endpoint.append(nxt)
    keys=torch.cat(H)
    out={"native":m.predict}
    def reader(mode,w,b):
        return lambda z,a:read(mode,w,b,z,hidden(m,z,a))
    for mode,targets in (("motion",motion),("endpoint",endpoint)):
        out[mode]=reader(mode,*solve(keys,torch.cat(targets)))
    cmds=torch.cat([m.action_encoder(u[:,j:j+3]) for j in range(3)])
    aw,ab=solve(cmds,torch.cat(motion))
    out["action_only"]=lambda z,a:z+a@aw+ab
    # Retain the same images, action statistics, and fitted capacity; corrupt only episode alignment.
    wrong=torch.cat([r.roll(1,0) for r in motion])
    out["wrong"]=reader("motion",*solve(keys,wrong))
    out["copy"]=lambda z,a:z
    return out


def rollout(predict,h,a):
    for j in range(h.shape[1]-1,a.shape[1]):
        new=predict(h[:,-3:],a[:,max(0,j-2):j+1])[:,-1:]
        h=torch.cat((h,new),1)
    return h


def branch_data(task,exclude):
    tag="segment-validation-branches" if task=="tworooms" else "choice-branches"
    raw="motion-rgb-new" if task=="tworooms" else "motion-rgb"
    with np.load(HERE/f"{tag}-{task}.npz") as d,np.load(HERE/f"{raw}-{task}.npz") as r:
        np.testing.assert_array_equal(d["ids"],r["ids"])
        ix=~np.isin(d["ids"],exclude)
        return (d["ids"][ix].tolist(),torch.from_numpy(r["pre"][ix]),torch.from_numpy(r["end"][ix]),
                torch.from_numpy(d["prefix"][ix]),torch.from_numpy(d["branches"][ix]),d["dist"][ix])


def cost(pred,goals):
    return (pred.double()[:,:,None]-goals.double()[:,None]).square().mean(-1)


def probe(q,y,dist):
    c=cost(q,y)
    stats=pair_metrics(c.numpy(),dist)
    relative=c-c[:,:1]
    centered=relative-relative.mean(1,keepdim=True)
    target_component=centered-centered.mean(2,keepdim=True)
    stats["interaction_energy"]=target_component.square().mean((1,2)).tolist()
    stats["preference_energy"]=centered.square().mean((1,2)).tolist()
    return stats


@torch.no_grad()
def evaluate(task,m,raw,u,plans,ids,branch):
    m.eval()
    train=encode(m,raw[:64])
    test=encode(m,raw[64:96])
    long=encode(m,raw[96:][:,[0,5]])
    g,pre,end,prev,arms,dist=branch
    h,y=encode(m,pre),encode(m,end)
    n,k=y.shape[:2]
    hist=h[:,:2].repeat_interleave(k,0)
    cmds=m.action_encoder(torch.cat((prev[:,None].expand(n,k,2,-1),arms[:,:,None]),2).flatten(0,1))
    plans_a=m.action_encoder(plans.flatten(0,1))
    actual=json.loads((HERE/f"transition-physics-{task}.json").read_bytes())
    assert ids[96:].tolist()==actual["groups"]
    out={"ids":g,"plans":actual["groups"],"test":ids[64:96].tolist(),"train":ids[:64].tolist(),"scores":{}}
    assert not set(out["train"])&set(g+out["test"]+out["plans"])
    for mode,predict in readouts(m,train,u[:64]).items():
        pred=rollout(predict,hist,cmds)[:,-1].reshape_as(y)
        terminal=rollout(predict,long[:,:1].repeat_interleave(6,0),plans_a)[:,-1].reshape(len(long),6,-1)
        c=cost(terminal,long[:,1:])
        shift=cost(terminal,long[:,1:].roll(1,0))
        trajectory=rollout(predict,test[:,:1],m.action_encoder(u[64:96]))[:,1:]
        stats=probe(pred,y,dist)
        stats["distance"]=choose(c[:,:,0].numpy(),np.array(actual["error"]))[0].tolist()
        stats["success"]=choose(c[:,:,0].numpy(),np.array(actual["success"]))[0].tolist()
        stats["picks"]=c[:,:,0].argmin(1).tolist()
        stats["ties"]=(c[:,:,0]==c[:,:,0].min(1,keepdim=True).values).sum(1).tolist()
        stats["swap_changes"]=(c.argmin(1)!=shift.argmin(1)).flatten().tolist()
        stats["trajectory_mse"]=(trajectory-test[:,1:]).square().mean((1,2)).tolist()
        out["scores"][mode]=stats
    out["images"]=probe(y,y,dist)
    return out


def run(task,seed,steps,modes):
    raw,u,plans,ids=prepare(task)
    branch=branch_data(task,ids[:64])
    for mode in modes:
        torch.manual_seed(seed)
        m=new_model(u.shape[-1],"zero_head" if mode=="zero" else "native")
        sig=SIGReg()
        optimizer=torch.optim.AdamW(m.parameters(),lr=5e-5,weight_decay=.001)
        sampler=torch.Generator().manual_seed(seed+315)
        initial=m.encoder.encoder.layer[0].attention.attention.query.weight.detach().clone()
        if mode=="initial":
            checkpoints=[0]
        else:
            checkpoints=[steps]
        for j in range(checkpoints[-1]+1):
            if j in checkpoints:
                out=evaluate(task,m,raw,u,plans,ids,branch)
                out["encoder_change"]=float((m.encoder.encoder.layer[0].attention.attention.query.weight.detach()-initial).abs().max())
                assert j==0 or out["encoder_change"]>0
                (HERE/f"episodic-displacement-{task}-{seed}-{j}-{mode}.json").write_text(json.dumps(out,allow_nan=False))
                print(task,mode,j,flush=True)
            if j==checkpoints[-1]:
                break
            batch=torch.randperm(64,generator=sampler)[:8]
            t=torch.randint(3,(8,1),generator=sampler)+torch.arange(4)
            torch.manual_seed(seed*1009+j)
            m.train()
            enc=m.encode({"pixels":images(raw[batch[:,None],t]),"action":u[batch[:,None],t[:,:3]]})
            z,a=enc["emb"],enc["act_emb"]
            ordinary=m.predict(z[:,:3],a)
            sig_loss=sig(z.transpose(0,1))
            m.predictor.eval()
            m.pred_proj.eval()
            if mode in ("motion","endpoint"):
                pred_loss=window_loss(m,z,a,mode)
            else:
                mid=m.predict(z[:,:2],a[:,:2])[:,-1:]
                last=m.predict(torch.cat((z[:,:2],mid),1),a)[:,-1]
                pred_loss=(ordinary-z[:,1:]).square().mean()+(last-z[:,3]).square().mean()
            optimizer.zero_grad()
            (pred_loss+.09*sig_loss).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()


if __name__=="__main__":
    torch.set_num_threads(2)
    TASK=sys.argv[1]
    run(TASK,int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
