"""Calibration-cost-inclusive wall-time comparison. Same head, clips and held-out panel as method_pilot."""
import json
import time
import numpy as np
import torch
from method_pilot import HERE,ROOT,TASKS,SEEDS,panel,model_for


def run(task):
    ps=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    tz,tu,ids=panel(task,HERE/f"fresh-{task}.npz")
    assert not set(ids).intersection(np.concatenate([p[2] for p in ps]))
    z=torch.cat([p[0] for p in ps])
    m=model_for(task,tu.shape[-1]//5).requires_grad_(False)
    a=m.action_encoder(torch.cat([p[1] for p in ps]))
    ta=m.action_encoder(tu)
    layer=m.pred_proj.net[-1]
    initial={k:v.detach().clone() for k,v in layer.state_dict().items()}
    def evaluate():
        with torch.no_grad():
            path=tz[:,:1]
            out=[]
            for j in range(5):
                nxt=m.predict(path[:,-3:],ta[:,max(0,j-2):j+1])[:,-1:]
                out.append((nxt[:,0]-tz[:,j+1]).square().mean(-1).tolist())
                path=torch.cat((path,nxt),dim=1)
        return out
    result={}
    for seed in SEEDS:
        for arm in np.random.default_rng(seed).permutation(["mse","two_step","metric","rotated","trust","trust_rotated","trust_scalar"]):
            layer.load_state_dict(initial)
            layer.requires_grad_(True)
            optim=torch.optim.AdamW(layer.parameters(),lr=5e-5,weight_decay=.001)
            sampler=torch.Generator().manual_seed(seed+315)
            gen=torch.Generator().manual_seed(seed)
            tick=time.perf_counter()
            if arm not in ("mse","two_step"):
                subset=torch.randperm(len(z),generator=gen)[:32]
                real=z[subset,2].detach().requires_grad_()
                ctx=torch.cat([z[subset,:2],real[:,None]],dim=1)
                future=m.predict(ctx,a[subset,:3])[:,-1]
                dirs=[]
                for i in range(8):
                    v=torch.randn(future.shape,generator=gen)
                    g=torch.autograd.grad(future,real,v,retain_graph=i<7)[0].detach()
                    dirs.append(torch.nn.functional.normalize(g,dim=-1))
                ds=torch.cat(dirs)
                metric=ds.T@ds/len(ds)
                if arm in ("rotated","trust_rotated"):
                    q=torch.linalg.qr(torch.randn(192,192,generator=gen)).Q
                    metric=q@metric@q.T
                if arm.startswith("trust"):
                    shrink=torch.linalg.inv(torch.eye(192)+192*metric)
                    if arm=="trust_scalar":
                        shrink=torch.eye(192)*(shrink.square().sum()/192).sqrt()
            setup=time.perf_counter()-tick
            steps=0
            while time.perf_counter()-tick<5.0:
                ii=torch.randint(len(z),(16,),generator=sampler)
                t=torch.randint(3,(16,1),generator=sampler)+torch.arange(4)
                x=z[ii[:,None],t]
                u=a[ii[:,None],t[:,:3]]
                pred=m.predict(x[:,:3],u)
                loss=(pred-x[:,1:]).square().mean()
                e=pred[:,1]-x[:,2]
                if arm in ("metric","rotated"):
                    loss=loss+((e@metric)*e).sum(-1).mean()
                if arm=="two_step":
                    new=torch.cat([x[:,:2],pred[:,1:2]],dim=1)
                    loss=loss+(m.predict(new,u)[:,-1]-x[:,3]).square().mean()
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(layer.parameters(),1.)
                if arm.startswith("trust"):
                    old_w=layer.weight.detach().clone()
                    old_b=layer.bias.detach().clone()
                optim.step()
                if arm.startswith("trust"):
                    with torch.no_grad():
                        layer.weight.copy_(old_w+shrink@(layer.weight-old_w))
                        layer.bias.copy_(old_b+shrink@(layer.bias-old_b))
                steps+=1
            elapsed=time.perf_counter()-tick
            result.setdefault(arm,[]).append(dict(seed=seed,steps=steps,seconds=elapsed,setup=setup,mse=evaluate()))
        (HERE/f"budget-{task}.json").write_text(json.dumps(result))
        print(task,seed,flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        run(task)
