"""Use the known next command to read an imagined state, without changing its reported value."""
import copy
import json
import sys
import numpy as np
import torch
from torch import nn
from method_pilot import HERE,ROOT,model_for,panel
from trace_offset import test_sets
from spatial_choice import score


class Reader(nn.Module):
    def __init__(self,d,ad):
        super().__init__()
        self.state=nn.Linear(d,8,bias=False)
        self.command=nn.Linear(ad,8)
        self.write=nn.Linear(8,d,bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self,motion,cmd):
        return self.write(self.state(motion)*(1+self.command(cmd).tanh()))


def train(task,actual_only=False):
    sets=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,u=(torch.cat([s[i] for s in sets]) for i in (0,1))
    ids=np.concatenate([s[2] for s in sets])
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    panels=test_sets(task,set(ids))
    # The exact same starts, candidate actions, supervised endpoints, and capacity in each arm.
    def options(mode,cmd,prev):
        if mode=="next":
            return cmd
        if mode=="past":
            return prev
        if mode=="blind":
            return torch.zeros_like(cmd)
        return cmd.roll(1,0)

    def predict(hist,mid,prefix,extra,reader,gate):
        move=reader(mid-hist[:,-1],gate)
        context=torch.cat([hist,(mid+move)[:,None]],1)
        return m.predict(context,torch.cat([prefix,extra[:,None]],1))[:,-1]

    @torch.no_grad()
    def evaluate(reader,mode):
        scores={}
        for tag,(_,pre,prev,act,y,dist) in panels.items():
            hist=pre[:,:2]
            n,k=act.shape[:2]
            prefix=m.action_encoder(prev)
            mid=m.predict(hist,prefix)[:,-1]
            raw=act.flatten(0,1)
            g=options(mode,raw,prev[:,-1].repeat_interleave(k,0))
            if mode=="wrong":
                # Closed candidate cycle per start, no cross-start mixing at evaluation.
                g=act.roll(1,1).flatten(0,1)
            out=predict(hist.repeat_interleave(k,0),mid.repeat_interleave(k,0),prefix.repeat_interleave(k,0),
                        m.action_encoder(act).flatten(0,1),reader,g).reshape_as(y)
            r=score(out,y,dist,"fork")
            r["mse"]=(out-y).square().mean((1,2)).tolist()
            scores[tag]=r
        return scores

    def oracle(actual=False):
        # Paired oracle. Each alternative's target is what the same frozen downstream model
        # would read from the observed middle image. This never uses the physical goal.
        res={}
        for tag,(_,pre,prev,act,y,dist) in panels.items():
            hist=pre[:,:2]
            n,k=act.shape[:2]
            prefix=m.action_encoder(prev)
            mid=m.predict(hist,prefix)[:,-1]
            h=hist.repeat_interleave(k,0)
            a=torch.cat([prefix[:,None].expand(n,k,2,-1),m.action_encoder(act)[:,:,None]],2).flatten(0,1)
            def step(v):
                return m.predict(torch.cat([h,v[:,None]],1),a)[:,-1].reshape_as(y)
            x=mid.repeat_interleave(k,0).requires_grad_(True)
            clean=step(pre[:,2].repeat_interleave(k,0)).detach()
            pred=step(x)
            reference=y if actual else clean
            grad=torch.autograd.grad((pred-reference).square().sum(),x)[0].reshape_as(y)
            norm=lambda v: torch.nn.functional.normalize(v,dim=-1,eps=1e-12)
            error_size=(mid-pre[:,2]).norm(dim=-1)[:,None,None]
            val={}
            with torch.no_grad():
                for mode,vec in (("native",torch.zeros_like(grad)),("next",norm(grad)),("past_menu",norm(grad.mean(1,keepdim=True)).expand_as(grad)),("wrong",norm(grad.roll(1,1)))):
                    est=step((mid[:,None]-.1*error_size*vec).reshape_as(x))
                    val[mode]={"propagated":(est-clean).square().mean((1,2)).tolist(),"actual":(est-y).square().mean((1,2)).tolist()}
                    if actual:
                        val[mode]["decision"]=score(est,y,dist,"fork")
                        if tag=="natural" and mode in ("next","past_menu"):
                            val[mode]["radii"]={}
                            for fraction in (.03,.3,1.):
                                q=step((mid[:,None]-fraction*error_size*vec).reshape_as(x))
                                val[mode]["radii"][str(fraction)]=score(q,y,dist,"fork")
            res[tag]=val
        return res

    if actual_only:
        result={"ids":{tag:v[0] for tag,v in panels.items()},"oracle":oracle(True)}
        (HERE/f"suffix-oracle-{task}.json").write_text(json.dumps(result,allow_nan=False))
        return
    result={"train":ids.tolist(),"ids":{tag:v[0] for tag,v in panels.items()},"oracle":oracle(),"seeds":{}}
    for seed in (117,941):
        torch.manual_seed(seed)
        base=Reader(z.shape[-1],u.shape[-1])
        result["native"]=evaluate(base,"next")
        result["seeds"][str(seed)]={}
        for mode in ("next","past","blind","wrong"):
            reader=copy.deepcopy(base)
            opt=torch.optim.AdamW(reader.parameters(),lr=.002,weight_decay=.001)
            rng=torch.Generator().manual_seed(seed+315)
            for _ in range(100):
                batch=torch.randperm(len(z),generator=rng)[:24]
                t=torch.randint(3,(24,1),generator=rng)+torch.arange(4)
                h=z[batch[:,None],t]
                cmd=u[batch[:,None],t[:,:3]]
                a=m.action_encoder(cmd)
                mid=m.predict(h[:,:2],a[:,:2])[:,-1]
                g=options(mode,cmd[:,2],cmd[:,1])
                pred=predict(h[:,:2],mid,a[:,:2],a[:,2],reader,g)
                loss=(pred-h[:,3]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            result["seeds"][str(seed)][mode]=evaluate(reader,mode)
            if mode=="next":
                result["seeds"][str(seed)]["swap_at_test"]=evaluate(reader,"wrong")
        head=m.pred_proj.net[-1]
        initial=copy.deepcopy(head.state_dict())
        head.requires_grad_(True)
        opt=torch.optim.AdamW(head.parameters(),lr=3e-5,weight_decay=.001)
        rng=torch.Generator().manual_seed(seed+315)
        for _ in range(100):
            batch=torch.randperm(len(z),generator=rng)[:24]
            t=torch.randint(3,(24,1),generator=rng)+torch.arange(4)
            h=z[batch[:,None],t]
            a=m.action_encoder(u[batch[:,None],t[:,:3]])
            mid=m.predict(h[:,:2],a[:,:2])[:,-1:]
            end=m.predict(torch.cat([h[:,:2],mid],1),a)[:,-1]
            loss=(end-h[:,3]).square().mean()+(m.predict(h[:,:3],a)-h[:,1:]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        result["seeds"][str(seed)]["two"]=evaluate(base,"next")
        head.load_state_dict(initial)
        head.requires_grad_(False)
        (HERE/f"suffix-read-{task}.json").write_text(json.dumps(result,allow_nan=False))
        print(task,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for t in (s for s in sys.argv[1:] if not s.startswith("--")):
        train(t,"--actual" in sys.argv)
