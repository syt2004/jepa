"""Use one observed branch to translate a cloud of predicted siblings before a common continuation."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,model_for
from motion_train import choose


@torch.no_grad()
def evaluate(model,task,full=False):
    with np.load(HERE/f"choice-branches-{task}.npz") as f, np.load(HERE/f"motion-follow-{task}.npz") as nxt:
        np.testing.assert_array_equal(f["ids"],nxt["ids"])
        pre,x,prefix,a=[torch.from_numpy(f[k]) for k in ("pre","end","prefix","branches")]
        y,c=torch.from_numpy(nxt["end"]).double(),torch.from_numpy(nxt["action"])
        dist,ids=nxt["dist"],f["ids"]
    n,k=x.shape[:2]
    def step(h,actions):
        return torch.cat([model.predict(s,model.action_encoder(ac))[:,-1] for s,ac in zip(h.split(48),actions.split(48))]).reshape_as(x)
    initial=pre[:,None].expand(n,k,3,-1).flatten(0,1)
    first=torch.cat([prefix[:,None].expand(n,k,2,-1),a[:,:,None]],2).flatten(0,1)
    p=step(initial,first)
    next_actions=torch.cat([prefix[:,None,-1:].expand(n,k,1,-1),a[:,:,None],c[:,None].expand(n,k,1,-1)],2).flatten(0,1)
    def advance(state):
        h=torch.cat([pre[:,None,1:].expand(n,k,2,-1),state[:,:,None]],2).flatten(0,1)
        return step(h,next_actions).double()
    delta=x-p
    targets={"native":p,"real":x,"logged":p+delta[:,:1]}
    if full:
        targets.update(mean=p+delta.mean(1,keepdim=True),wrong=p+delta[:,:1].roll(1,0),
                       logged_only=torch.cat([x[:,:1],p[:,1:]],1))
    # The preceding recorded frame is shared by every candidate: correcting it before
    # the fork requires no assumption about the independence of actions and errors.
    shared=model.predict(pre[:,:2],model.action_encoder(prefix))[:,-1]
    pre_bad=torch.cat([pre[:,:2],shared[:,None]],1)
    earlier=step(pre_bad[:,None].expand(n,k,3,-1).flatten(0,1),first)
    before={"rollout":earlier,"real_prefix":p,"grounded":p+(x-p)[:,:1],"true_end":x}
    comparisons={}
    for name,mid in before.items():
        pred=mid.double()
        for horizon in ("fork","common"):
            truth=x.double() if horizon=="fork" else y
            if horizon=="common":
                # Hold earlier history factual to attribute changes to the branch states.
                pred=advance(mid)
            center=lambda v:v-v.mean(1,keepdim=True)
            observations={}
            for start in (0,1):
                val=pred[:,start:]
                true=truth[:,start:]
                err=center(val)-center(true)
                observations[str(start)]={"err":err.square().sum((1,2)).tolist(),"energy":center(true).square().sum((1,2)).tolist()}
                if horizon=="common":
                    cost=(val[:,:,None]-true[:,None]).square().mean(-1).numpy()
                    taken,best=choose(cost,dist[:,start:,start:],True)
                    observations[str(start)]["regret"]=(taken-best).mean(1).tolist()
            comparisons[name+"_"+horizon]=observations
    result={}
    for key,middle in targets.items():
        out=advance(middle)
        result[key]={}
        for start in (0,1):
            # Excluding the reference branch tests transfer to unobserved alternatives.
            val=out[:,start:]
            truth=y[:,start:]
            ds=dist[:,start:,start:]
            centered=lambda t:t-t.mean(1,keepdim=True)
            cost=(val[:,:,None]-truth[:,None]).square().mean(-1).numpy()
            chosen,best=choose(cost,ds,True)
            result[key][str(start)]={"err":(centered(val)-centered(truth)).square().sum((1,2)).tolist(),
                                     "energy":centered(truth).square().sum((1,2)).tolist(),
                                     "regret":(chosen-best).mean(1).tolist()}
    return {"ids":ids.tolist(),"scores":result,"before_fork":comparisons}


def prefix_loss(predict,x,act,alternative,mode):
    n=len(x)
    first=predict(x[:,:2],act[:,:2])[:,-1]
    commands=torch.stack([act,torch.cat([act[:,:2],alternative[:,None]],1)],1).flatten(0,1)
    def fork(z):
        history=torch.cat([x[:,:2],z[:,None]],1).repeat_interleave(2,0)
        return predict(history,commands)[:,-1].reshape(n,2,-1)
    s=fork(first)
    factual=(s[:,0]-x[:,3]).square().mean()
    if mode=="two":
        return factual
    with torch.no_grad():
        clean=fork(x[:,2])
        effect=clean[:,1]-clean[:,0]
        if mode=="shuffled":
            effect=effect.roll(1,0)
    if mode=="endpoint":
        r=s-clean
        norm=r.detach().norm()/2
    elif mode=="grounded":
        r=s[:,1]-(x[:,3].detach()+effect)
        norm=r.detach().norm()
    else:
        r=(s[:,1]-s[:,0])-effect
        norm=2**.5*r.detach().norm()
    scale=(s[:,0]-x[:,3]).detach().norm()/norm.clamp_min(1e-12)
    return factual+scale*r.square().mean()


def loss(predict,x,act,other,mode):
    # x[:,2] is reached by the recorded middle action; its sibling is unobserved.
    b=len(x)
    actions=torch.stack([act[:,1],other],1)
    first=torch.cat([act[:,None,:1].expand(b,2,1,-1),actions[:,:,None]],2).flatten(0,1)
    past=x[:,None,:2].expand(b,2,2,-1).flatten(0,1)
    p=predict(past,first)[:,-1].reshape(b,2,-1)
    second=torch.cat([first,act[:,None,2:3].expand(b,2,1,-1).flatten(0,1)],1)
    def advance(state):
        h=torch.cat([past,state.flatten(0,1)[:,None]],1)
        return predict(h,second)[:,-1].reshape(b,2,-1)
    s=advance(p)
    ordinary=(s[:,0]-x[:,3]).square().mean()
    if mode in ("two","double"):
        return 2*ordinary if mode=="double" else ordinary
    with torch.no_grad():
        correction=x[:,2]-p[:,0]
        if mode=="wrong":
            correction=correction.roll(1,0)
        teacher=advance(p+correction[:,None])
        difference=teacher[:,1]-teacher[:,0]
    contrast=s[:,1]-s[:,0]
    if mode=="absolute":
        residual=s-teacher
        fit=residual.square().mean()
        norm=residual.detach().norm()/2
    else:
        residual=contrast-difference
        fit=residual.square().mean()
        norm=2**.5*residual.detach().norm()
    scale=(s[:,0]-x[:,3]).detach().norm()/norm.clamp_min(1e-12)
    return ordinary+fit*scale


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        with np.load(HERE/f"choice-branches-{task}.npz") as f:
            m=model_for(task,f["branches"].shape[-1]//5).eval()
        d=evaluate(m,task,True)
        (HERE/f"anchor-oracle-{task}.json").write_text(json.dumps(d,allow_nan=False))
