"""Does the writer learn less consequential middle errors on unseen logged histories?"""
import json
import sys

import numpy as np
import torch

from forecast_rotation import branch, training_data
from method_pilot import HERE, model_for
from prefix_news_probe import ratios
from sparse_rollout_cached import loss
from trace_offset import test_sets


@torch.no_grad()
def assess(model, frozen, h, pre, options, y):
    mid = model.predict(h[:,:2],model.action_encoder(pre))[:,-1]
    q = branch(model,h,pre,options,mid)
    read = branch(frozen,h,pre,options,mid)
    teacher = branch(frozen,h,pre,options,h[:,2])
    return {"propagated":(read.double()-teacher).square().mean((1,2)).tolist(),
            "middle":(mid.double()-h[:,2]).square().mean(1).tolist(),
            "end":(q.double()-y).square().mean((1,2)).tolist()}


def run(task):
    test,h,pre,ops,y,_ = test_sets(task,set())["shared"]
    ids,z,u = training_data(task,set(test))
    frozen = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    initial = assess(frozen,frozen,h,pre,ops,y)
    arms = {}
    for seed in (523,1537,3929):
        for mode in ("single","full","teacher","routed"):
            m = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
            for module in (m.predictor,m.action_encoder,m.pred_proj):
                module.requires_grad_(True)
            opt = torch.optim.SGD((p for p in m.parameters() if p.requires_grad),lr=1e-4)
            gen = torch.Generator().manual_seed(seed)
            pool = torch.randperm(len(z),generator=gen)[:64]
            for _ in range(12):
                ix = pool[torch.randperm(len(pool),generator=gen)[:16]]
                t = torch.randint(3,(16,1),generator=gen)+torch.arange(4)
                x,raw = z[ix[:,None],t],u[ix[:,None],t[:,:3]]
                subset = torch.randperm(len(ix),generator=gen)[:4]
                if mode=="single":
                    obj = (m.predict(x[:,:3],m.action_encoder(raw))-x[:,1:]).square().mean()
                else:
                    obj = loss(m,x,raw,subset,mode)/2
                opt.zero_grad()
                obj.backward()
                opt.step()
            arms.setdefault(mode,[]).append(assess(m,frozen,h,pre,ops,y))
    gains = {}
    for mode in arms:
        gains[mode] = {}
        for metric,base in initial.items():
            arr = np.mean([r[metric] for r in arms[mode]],0)
            for k in ("single","teacher","full"):
                other = np.mean([r[metric] for r in arms[k]],0)
                gains[mode].setdefault(metric,{})[k]=ratios(100*(other-arr),np.array(base))
    out = {"pool":ids.tolist(),"starts":test,"seeds":[523,1537,3929],"updates":12,
           "base":initial,"scores":arms,"gains":gains}
    (HERE/f"sparse-rollout-transfer-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,{k:{j:round(v[0],4) for j,v in vals.items()} for k,vals in gains["routed"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        run(name)
