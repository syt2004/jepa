"""Exact sampling variance at equal terminal counts for a fixed differentiable minibatch."""
import json
import sys

import numpy as np
import torch

from forecast_rotation import training_data
from method_pilot import HERE, model_for
from sadl_transport import images, load, source


def audit(m,z,u):
    n = len(z)
    w = .75
    ac = m.action_encoder(u)
    mid = m.predict(z[:,:2],ac[:,:2])[:,1]
    obs = z[:,2]
    def risk(s):
        end = m.predict(torch.cat((z[:,:2],s[:,None]),1),ac)[:,-1]
        return (end-z[:,3]).square().mean(1)
    lo,hi,center = [risk(s) for s in (obs,mid,(1-w)*obs+w*mid)]
    pars = [v for v in m.parameters() if v.requires_grad]
    def variation(losses):
        mean = None
        scatter = torch.tensor(0.,dtype=torch.float64)
        for count,value in enumerate(losses,1):
            gs = torch.autograd.grad(value,pars,retain_graph=True)
            g = torch.cat([v.reshape(-1) for v in gs]).double()
            if mean is None:
                mean = g.clone()
            diff = g-mean
            mean += diff/count
            scatter += diff.dot(g-mean)
        return float(scatter)/(n-1)
    delta = variation((1-w)*lo+w*hi-center)
    endpoints = variation(hi-lo)
    # Four of 16 get both endpoints. Among the remaining twelve, exactly
    # nine get the rollout and three get the observation. Assignment is exchangeable.
    return {"gap":(8-1)/n*delta,"simple_equal_cost":.75*w*(1-w)/n*endpoints,
            "simple_one_read":w*(1-w)/n*endpoints}


def run(task,models):
    ids,z,raw = training_data(task,set())
    ix = torch.randperm(len(ids),generator=torch.Generator().manual_seed(81083))[:16]
    m = model_for(task,raw.shape[-1]//5).eval().requires_grad_(False)
    def enable(m):
        for module in (m.predictor,m.action_encoder,m.pred_proj):
            module.requires_grad_(True)
        if hasattr(m,"shared_core"):
            m.shared_core.requires_grad_(True)
    enable(m)
    res = {"native":audit(m,z[ix,:4],raw[ix,:3])}
    x,acts,sids = images(task)
    ix2 = np.random.default_rng(81083).permutation(len(x))[:16]
    stats = json.loads((HERE/f"sadl-scale-{'tworoom' if task=='tworooms' else task}.json").read_bytes())
    u = torch.tensor((acts[ix2]-stats["mean"])/stats["std"],dtype=torch.float32).reshape(16,5,-1)[:,:3]
    for seed,m in models.items():
        enable(m)
        codes = []
        with torch.no_grad():
            for idx in np.array_split(ix2,4):
                px = torch.from_numpy(x[idx,:4]).permute(0,1,4,2,3).float()/255
                px = (px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
                codes.append(m.encode({"pixels":px})["emb"])
        res[str(seed)] = audit(m,torch.cat(codes),u)
    print(task,{k:round(v["gap"]/v["simple_equal_cost"],3) for k,v in res.items()},flush=True)
    (HERE/f"terminal-exact-variance-{task}.json").write_text(json.dumps(
        dict(scores=res,native_ids=ids[ix].tolist(),sadl_ids=sids[ix2].tolist()),allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    module = source()
    models = {seed:load(seed,module) for seed in (3072,3073,3074)}
    for task in sys.argv[1:]:
        run(task,models)
