"""Learn action contrasts invariant to where a recorded control block is split."""
import copy
import json
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from log_displacement import views
from method_pilot import HERE,ROOT,panel
from motion_train import choose
from witness_switch import pair_metrics


class Block(nn.Module):
    def __init__(self,dim,control):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2*dim+5*control+5,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,dim))

    def forward(self,z,previous_change,u):
        k=u.shape[1]
        mask=u.new_ones(len(u),k)
        inputs=torch.cat((z,previous_change,F.pad(u,(0,0,0,5-k)).flatten(1),F.pad(mask,(0,5-k))),1)
        return z+(k/5)*self.net(inputs)


def paths(model,z,velocity,u,cut):
    direct=model(z,velocity,u)
    mid=model(z,velocity,u[:,:cut])
    return direct,model(mid,velocity,u[:,cut:])


@torch.no_grad()
def evaluate(model,sets,plan,mu,scale,held):
    def norm(v):
        return (v-mu)/scale
    def advance(z,vel,a):
        return model(z,vel,a.reshape(len(z),5,-1))
    tz,tu,_=held
    start=norm(tz[:,0])
    prior=start
    zs=[]
    for c in tu.unbind(1):
        step=advance(start,start-prior,c)
        prior,start=start,step
        zs.append(step*scale+mu)
    scores={"mse":(torch.stack(zs,1)-tz[:,1:]).square().mean((1,2)).tolist()}
    for tag,(_,raw,prefix,actions,ys,dist) in sets.items():
        h=norm(raw)
        n,k=actions.shape[:2]
        mid=advance(h[:,1],h[:,1]-h[:,0],prefix[:,1])
        z=mid.repeat_interleave(k,0)
        vel=(mid-h[:,1]).repeat_interleave(k,0)
        cmd=actions.reshape(n*k,5,-1)
        p,alt=paths(model,z,vel,cmd,1)
        q=p.reshape(n,k,-1)*scale+mu
        y=ys.double()
        c=(q.double()[:,:,None]-y[:,None]).square().mean(-1)
        rec=pair_metrics(c.numpy(),dist)
        def center(v):
            return v-v.mean(1,keepdim=True)
        dif=center(q.double()-y)
        rec["difference_error"]=dif.square().mean((1,2)).tolist()
        rec["response_energy"]=center(q.double()).square().mean((1,2)).tolist()
        rec["true_energy"]=center(y).square().mean((1,2)).tolist()
        rec["cut_disagreement"]=center((p-alt).double().reshape(n,k,-1)*scale).square().mean((1,2)).tolist()
        i,j=torch.triu_indices(k,k,offset=1)
        dy=y[:,i]-y[:,j]
        valid=dy.norm(dim=-1)>1e-10
        cosine=F.cosine_similarity(q[:,i].double()-q[:,j].double(),dy,dim=-1)
        rec["angle_sum"]=(cosine*valid).sum(1).tolist()
        rec["angle_count"]=valid.sum(1).tolist()
        scores[tag]=rec
    z,g,act,_,ok,err=plan
    z=norm(z[:,0]).repeat_interleave(6,0)
    old=z
    for cmd in act.flatten(0,1).unbind(1):
        nxt=advance(z,z-old,cmd)
        old,z=z,nxt
    q=(z*scale+mu).reshape(len(g),6,-1)
    c=(q.double()-g.double()).square().mean(-1).numpy()
    scores["plan"]={"success":choose(c,ok)[0].tolist(),"distance":choose(c,err)[0].tolist()}
    return scores


def run(task,angle=False):
    source=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    frames,controls=(torch.cat([s[j] for s in source]) for j in (0,1))
    all_ids=np.concatenate([s[2] for s in source])
    sets,plan=views(task,all_ids)
    held=panel(task,HERE/f"fresh-{task}.npz")
    assert not set(all_ids)&set(held[2])
    result={"ids":{k:v[0] for k,v in sets.items()},"plan_ids":plan[3],"held":held[2].tolist(),"seeds":{}}
    for seed in (117,941):
        gen=torch.Generator().manual_seed(seed)
        ix=torch.randperm(len(frames),generator=gen)[:80]
        z,u=frames[ix],controls[ix].reshape(80,5,5,-1)
        mu=z.mean((0,1))
        scale=(z-mu).square().mean().sqrt().clamp_min(1e-7)
        z=(z-mu)/scale
        torch.manual_seed(seed)
        reference=Block(z.shape[-1],u.shape[-1])
        batches=[(torch.randperm(80,generator=gen)[:32],torch.randint(1,4,(32,),generator=gen),2+j%2) for j in range(240)]
        entry={"train":all_ids[ix].tolist(),"arms":{}}
        modes=("ordinary","unit","unit_wrong","length","contrast") if angle else ("ordinary","whole","contrast","common","wrong","direct")
        for mode in modes:
            model=copy.deepcopy(reference)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
            ratios=[]
            for sample,t,cut in batches:
                anchor=z[sample,t]
                velocity=anchor-z[sample,t-1]
                a=u[sample,t]
                factual,split=paths(model,anchor,velocity,a,cut)
                cont=torch.cat((a[:,:cut],a.roll(1,0)[:,cut:]),1)
                other,other_split=paths(model,anchor,velocity,cont,cut)
                future=z[sample,t+1]
                following=model(factual,factual-anchor,u[sample,t+1])
                target=z[sample,t+2]
                direct=(factual-future).square().mean()
                sup=(direct+(split-future).square().mean())/2+(following-target).square().mean()
                if mode=="direct":
                    sup=direct+(following-target).square().mean()
                loss=sup
                if mode not in ("ordinary","direct"):
                    d1=factual-split
                    d2=other-other_split
                    if mode=="whole":
                        aux=(d1.square().mean()+d2.square().mean())/2
                    elif mode=="common":
                        aux=((d1+d2)/2).square().mean()
                    elif mode in ("unit","unit_wrong","length"):
                        # A shared middle state is held fixed when exchanging the continuation.
                        effect=factual-other
                        split_effect=split-other_split
                        if mode=="unit_wrong":
                            split_effect=split_effect.roll(1,0)
                        if mode=="length":
                            aux=(effect.norm(dim=-1)-split_effect.norm(dim=-1)).square().mean()
                        else:
                            aux=(1-F.cosine_similarity(effect,split_effect,dim=-1,eps=1e-10)).mean()
                    else:
                        if mode=="wrong":
                            d2=d2.roll(1,0)
                        aux=((d1-d2)/2).square().mean()
                    # Equal auxiliary gradient budget at the prediction head across all mechanisms.
                    w=model.net[-1].weight
                    g0=torch.autograd.grad(sup,w,retain_graph=True)[0].detach()
                    g1=torch.autograd.grad(aux,w,retain_graph=True)[0].detach()
                    factor=(.25*g0.norm()/g1.norm().clamp_min(1e-12)).clamp(max=100.)
                    ratios.append(float(factor*g1.norm()/g0.norm().clamp_min(1e-12)))
                    loss=loss+factor*aux
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            record=evaluate(model.eval(),sets,plan,mu,scale,held)
            record["gradient_fraction"]=float(np.mean(ratios)) if ratios else 0.
            entry["arms"][mode]=record
        result["seeds"][str(seed)]=entry
        stem="partition-angle" if angle else "action-partition"
        (HERE/f"{stem}-{task}.json").write_text(json.dumps(result,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in (a for a in sys.argv[1:] if not a.startswith("--")):
        run(task,"--angle" in sys.argv)
