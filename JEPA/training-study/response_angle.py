"""Test what the real middle teaches about magnitude and direction of the candidate action response."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from useful_residual import systems,panels_for
from method_pilot import HERE,ROOT,SEEDS,panel
from motion_train import measure,choose
from order_train import Corrected,order_scores


def angular_loss(s,t,mode):
    # At nonzero s, the angle gradient at the response is exactly perpendicular to s.
    t=t.detach()
    if mode=="full":
        return .5*(s-t).square().mean()
    size=s.norm(dim=1)
    unit=F.normalize(s,dim=1,eps=1e-10)
    if mode=="radius":
        return .5*(size-t.norm(dim=1)).square().mean()/s.shape[1]
    target=F.normalize(t,dim=1,eps=1e-10)
    if mode=="wrong":
        target=target.roll(1,0)
    return (size.detach().square()*(1-(target*unit).sum(1))).mean()/s.shape[1]


def run(task):
    x,a,ids,m=systems(task)
    def feat(h,ac):
        out=[]
        for v,c in zip(h.split(48),ac.split(48)):
            w=m.predictor(v,c)
            out.append(m.pred_proj.net[:-1](w.flatten(0,1)).reshape(len(v),v.shape[1],-1))
        return torch.cat(out)
    head=m.pred_proj.net[-1]
    init={k:v.clone() for k,v in head.state_dict().items()}
    panels=panels_for(task)
    wrapper=Corrected(m,None,"native")
    pack={"train":ids.tolist(),"ids":{k:v["ids"].tolist() for k,v in panels.items()},"branches":{},"arms":{}}
    for tag,src in panels.items():
        if tag=="external":
            continue
        state=torch.from_numpy(src["pre"])
        commands=m.action_encoder(torch.from_numpy(src["branches"]))
        prefix=m.action_encoder(torch.from_numpy(src["prefix"]))
        y=torch.from_numpy(src["end"]).double()
        n,k=y.shape[:2]
        mid=m.predict(state[:,:2],prefix)[:,-1]
        act=torch.cat([prefix[:,None].expand(n,k,2,-1),commands[:,:,None]],2).flatten(0,1)
        def forecast(center):
            h=torch.cat([state[:,:2],center[:,None]],1).repeat_interleave(k,0)
            return head(feat(h,act)[:,-1]).reshape_as(y).double()
        student,teacher=forecast(mid),forecast(state[:,2])
        mean=lambda v:v.mean(1,keepdim=True)
        s,t=student-mean(student),teacher-mean(teacher)
        norms=lambda v:v.flatten(1).norm(dim=1)[:,None,None].clamp_min(1e-12)
        row={}
        for name,effect in {"native":s,"teacher":t,"true_direction":t*norms(s)/norms(t),
                            "true_magnitude":s*norms(t)/norms(s)}.items():
            # Same centroid for all choices, so the measured change comes solely from action differences.
            pred=mean(student)+effect
            cost=(pred[:,:,None]-y[:,None]).square().mean(-1).numpy()
            actual,best=choose(cost,src["dist"],True)
            row[name]={"effect":(effect-(y-mean(y))).square().sum((1,2)).tolist(),"regret":(actual-best).mean(1).tolist()}
        pack["branches"][tag]=row
    # Prepare one donor from a different training episode for each four-frame window.
    gen=torch.Generator().manual_seed(60931)
    index=torch.arange(len(x))
    other=((index//3+torch.randint(1,len(ids),(len(x),),generator=gen))%len(ids))*3+index%3
    assert (index//3!=other//3).all()
    alt=torch.cat([a[:,:2],a[other,2:3]],1)
    clean=feat(x[:,:3],a)
    target=head(feat(x[:,:3],alt)[:,-1])-head(clean[:,-1])
    mid=head(clean[:,1:2])
    h=torch.cat([x[:,:2],mid],1)
    log=feat(h,a)[:,-1]
    alternative=feat(h,alt)[:,-1]
    held=panel(task,HERE/f"fresh-{task}.npz")
    assert not set(held[2])&set(ids)
    for seed in SEEDS:
        gen=torch.Generator().manual_seed(seed+315)
        batches=[]
        for _ in range(48):
            eps=torch.randperm(len(ids),generator=gen)[:16]
            batches.append(3*eps+torch.randint(3,(16,),generator=gen))
        for mode in ("two","angle","full","radius","wrong"):
            head.load_state_dict(init)
            head.requires_grad_(True)
            opt=torch.optim.AdamW(head.parameters(),lr=5e-5,weight_decay=.001)
            for ix in batches:
                first=head(clean[ix])
                end=head(log[ix])
                loss=(first-x[ix,1:]).square().mean()+(end-x[ix,3]).square().mean()
                if mode!="two":
                    loss=loss+angular_loss(head(alternative[ix])-end,target[ix],mode)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            head.requires_grad_(False)
            result={"general":measure(wrapper,panels["primary"],held,task),"order":{}}
            for tag,src in panels.items():
                result["order"][tag]=order_scores(m,wrapper,"native",src,tag,task)["scores"]["rollout"]
            pack["arms"].setdefault(mode,{})[str(seed)]=result
    (HERE/f"response-angle-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
