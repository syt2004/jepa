"""Paired LeWM head fine-tuning. Four-frame training windows, no test-driven checkpoint selection."""
import json
import time
import sys
import numpy as np
import torch
from torch.nn import functional as F
from innovation_audit import HERE, ROOT, TASKS, model_for

ARMS=("mse","random","vjp","two_step","centered","fixed_two")
SEEDS=(117,941,2027)
STEPS=36

def panel(task,path):
    with np.load(path) as p:
        z=torch.from_numpy(p["anchors"])
        u=torch.tensor((p["actions"]-p["mean"])/p["sd"],dtype=torch.float32).reshape(len(z),5,-1)
        ids=p["eps"]//101 if task=="pusht" else p["eps"]
    return z,u,ids

def learn(task):
    panels=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    test=panel(task,HERE/f"fresh-{task}.npz")
    all_ids=np.concatenate([p[2] for p in panels]+[test[2]])
    assert len(set(all_ids))==len(all_ids)
    train=torch.cat([p[0] for p in panels])
    m=model_for(task,test[1].shape[-1]//5).requires_grad_(False)
    actions=m.action_encoder(torch.cat([p[1] for p in panels])).detach()
    tz=test[0]
    ta=m.action_encoder(test[1]).detach()
    layer=m.pred_proj.net[-1]
    initial={k:v.detach().clone() for k,v in layer.state_dict().items()}
    def reader(z,a):
        # All reader parameters are frozen for this invocation. Input gradients remain live.
        h=m.predictor(z,a)
        h=m.pred_proj.net[:-1](h.flatten(0,1))
        return F.linear(h,layer.weight.detach(),layer.bias.detach()).reshape(len(z),z.shape[1],-1)[:,-1]
    @torch.no_grad()
    def evaluate():
        x=tz[:,:1]
        errors=[]
        for j in range(5):
            new=m.predict(x[:,-3:],ta[:,max(0,j-2):j+1])[:,-1:]
            errors.append((new[:,0]-tz[:,j+1]).square().mean(-1).tolist())
            x=torch.cat((x,new),1)
        return errors
    original=evaluate()
    layer.requires_grad_(True)
    results={}
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(ARMS)
        for arm in order:
            layer.load_state_dict(initial)
            optim=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            gen=torch.Generator().manual_seed(seed)
            sampling=torch.Generator().manual_seed(seed+315)
            tick=time.perf_counter()
            for _ in range(STEPS):
                ids=torch.randint(len(train),(16,),generator=sampling)
                t=torch.randint(3,(16,1),generator=sampling)+torch.arange(4)
                z=train[ids[:,None],t]
                a=actions[ids[:,None],t[:,:3]]
                pred=m.predict(z[:,:3],a)
                loss=(pred-z[:,1:]).square().mean()
                mid=pred[:,1]
                actual=z[:,2]
                err=mid-actual
                def ctx(x):return torch.cat((z[:,:2],x[:,None]),1)
                if arm in ("random","vjp"):
                    v=torch.randn(actual.shape,generator=gen)
                    if arm=="vjp":
                        real=actual.detach().requires_grad_(True)
                        v=torch.autograd.grad(reader(ctx(real),a),real,v)[0].detach()
                    loss=loss+(F.normalize(v,dim=-1)*err).sum(-1).square().mean()
                elif arm=="two_step":
                    loss=loss+(m.predict(ctx(mid),a)[:,-1]-z[:,3]).square().mean()
                elif arm in ("fixed_two","centered"):
                    target=z[:,3] if arm=="fixed_two" else reader(ctx(actual),a).detach()
                    loss=loss+(reader(ctx(mid),a)-target).square().mean()
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.)
                optim.step()
            seconds=time.perf_counter()-tick
            results.setdefault(arm,[]).append(dict(seed=seed,seconds=seconds,mse=evaluate()))
        (HERE/f"method-pilot-{task}.json").write_text(json.dumps(dict(steps=STEPS,ids=test[2].tolist(),original=original,results=results)))
        print(task,seed,flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:] or TASKS:
        learn(task)
