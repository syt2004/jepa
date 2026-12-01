"""Full-predictor test of teacher-forced control variates for sparse rollout gradients."""
import json
import sys
import time

import numpy as np
import torch

from forecast_rotation import training_data
from method_pilot import HERE, model_for


MODES = ("zero","teacher","routed")


def loss(model, z, raw, subset, mode, horizon=2):
    n = len(z)
    ac = model.action_encoder(raw)
    ctx = z[:,:3]
    if mode == "routed" and not ctx.requires_grad:
        ctx = ctx.detach().requires_grad_()
    native = model.predict(ctx,ac)
    original = (native-z[:,1:]).square().mean()
    idx = torch.arange(n,device=z.device) if mode=="full" else subset
    history = 4-horizon
    state = torch.cat((ctx[idx,:history],native[idx,history-1:history]),1)
    while state.shape[1] < 3:
        step = model.predict(state,ac[idx,:state.shape[1]])[:,-1:]
        state = torch.cat((state,step),1)
    rolled = model.predict(state,ac[idx])[:,-1]
    result = original+(rolled-z[idx,3]).square().mean()
    if mode in ("zero","full"):
        return result
    weights = torch.ones(n,device=z.device)
    weights[subset] -= n/len(subset)
    proxy = (weights*(native[:,2]-z[:,3]).square().mean(1)).mean()
    if mode=="routed":
        cotangent, = torch.autograd.grad(proxy,ctx,retain_graph=True)
        responsibility = cotangent[:,history:].detach().clone()
        for position in range(2,history,-1):
            inherited, = torch.autograd.grad(native[:,position-1],ctx,
                grad_outputs=responsibility[:,position-history].clone(),retain_graph=True)
            responsibility[:,:position-history] += inherited[:,history:position].detach()
        change = native[:,history-1:-1]-ctx[:,history:]
        proxy = proxy + ((change-change.detach())*responsibility).sum()
    return result+proxy


def run(task, timing, horizon=2):
    ids,z,u = training_data(task,set())
    model = model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    for module in (model.predictor,model.action_encoder,model.pred_proj):
        module.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    batch = 16
    seeds = (7727,2833,2341,6101) if not timing else (7727,)
    rows = []
    for seed in seeds:
        gen = torch.Generator().manual_seed(seed)
        ix = torch.randperm(len(z),generator=gen)[:batch]
        t = torch.randint(3,(batch,1),generator=gen)+torch.arange(4)
        zz,aa = z[ix[:,None],t],u[ix[:,None],t[:,:3]]
        groups = torch.randperm(batch,generator=gen).chunk(4)
        def gradient(mode, subset):
            model.zero_grad(set_to_none=True)
            loss(model,zz,aa,subset,mode,horizon).backward()
            return torch.cat([p.grad.detach().reshape(-1) for p in parameters])
        ref = gradient("full",groups[0])
        scores = {}
        if not timing:
            for mode in MODES:
                total = torch.zeros_like(ref)
                errors = []
                for group in groups:
                    got = gradient(mode,group)
                    errors.append(float((got-ref).square().sum()))
                    total += got/4
                relative_bias = float((total-ref).norm()/ref.norm())
                assert relative_bias < 2e-5, (mode, relative_bias)
                scores[mode] = [np.mean(errors), relative_bias]
            rows.append({"ids":ids[ix].tolist(),"gradient":scores,"reference_norm":float(ref.norm())})
        else:
            elapsed = {mode:[] for mode in ("full",*MODES,"teacher_half","zero_half")}
            for repeat in range(9):
                for j in torch.randperm(len(elapsed),generator=gen).tolist():
                    name = list(elapsed)[j]
                    subset = groups[repeat%4]
                    if name.endswith("_half"):
                        subset = torch.cat((subset,groups[(repeat+1)%4]))
                    model.zero_grad(set_to_none=True)
                    start = time.perf_counter()
                    loss(model,zz,aa,subset,name.split("_")[0],horizon).backward()
                    elapsed[name].append(time.perf_counter()-start)
            rows.append({k:v[1:] for k,v in elapsed.items()})
    tag = "timing" if timing else "gradients"
    if horizon==3:
        tag += "-three"
    (HERE/f"sparse-rollout-{tag}-{task}.json").write_text(json.dumps(rows,allow_nan=False))
    if timing:
        print(task,{k:round(float(np.median(v)),3) for k,v in rows[0].items()},flush=True)
    else:
        e = {k:np.mean([v["gradient"][k][0] for v in rows]) for k in MODES}
        print(task,{k:round(100*(1-e["routed"]/v),2) for k,v in e.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in (a for a in sys.argv[1:] if not a.startswith("--")):
        run(name,"--timing" in sys.argv,3 if "--three" in sys.argv else 2)
