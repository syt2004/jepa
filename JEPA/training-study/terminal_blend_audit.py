"""At the same number of terminal tokens, measure gradient errors and exact path dependence."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import training_data
from method_pilot import HERE, model_for
from sparse_rollout_cached import loss as native
from terminal_blend import loss


def run(task):
    ids,z,raw = training_data(task,set())
    m = model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    for module in (m.predictor,m.action_encoder,m.pred_proj):
        module.requires_grad_(True)
    pars = [p for p in m.parameters() if p.requires_grad]
    rows = []
    for seed in (1607,3449,7127,8893):
        gen = torch.Generator().manual_seed(seed)
        ix = torch.randperm(len(ids),generator=gen)[:16]
        tt = torch.randint(3,(16,1),generator=gen)+torch.arange(4)
        x,u = z[ix[:,None],tt],raw[ix[:,None],tt[:,:3]]
        groups = torch.randperm(16,generator=gen).reshape(8,2)
        def gradient(mode,indices):
            fn = loss if mode in ("gap","blend","choice") else native
            g = torch.autograd.grad(fn(m,x,u,indices,mode),pars)
            return torch.cat([v.reshape(-1) for v in g])
        ref = gradient("full",groups[0])
        row = {"ids":ids[ix].tolist(),"squared_error":{},"relative_bias":{}}
        for mode in ("teacher","teacher_half","routed","choice","blend","gap"):
            subsets = groups
            if mode in ("teacher","routed","choice"):
                subsets = groups.reshape(4,4)
            if mode=="teacher_half":
                subsets = groups.reshape(2,8)
            if mode=="blend":
                subsets = groups[:1]
            total = torch.zeros_like(ref)
            errors = []
            for indices in subsets:
                if mode=="choice":
                    indices = torch.arange(16)[~torch.isin(torch.arange(16),indices)]
                draw = gradient(mode.split("_")[0],indices)
                total += draw/len(subsets)
                errors.append(float((draw-ref).square().sum()))
            bias = float((total-ref).norm()/ref.norm())
            if mode!="blend":
                assert bias<4e-5,(task,mode,bias)
            row["squared_error"][mode] = float(np.mean(errors))
            row["relative_bias"][mode] = bias
        rows.append(row)
    (HERE/f"terminal-blend-audit-{task}.json").write_text(json.dumps(rows,allow_nan=False))
    e = {k:sum(r["squared_error"][k] for r in rows) for k in rows[0]["squared_error"]}
    print(task,{k:round(v/e["routed"],3) for k,v in e.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in sys.argv[1:]:
        run(t)
