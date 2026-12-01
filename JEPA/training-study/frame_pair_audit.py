"""Compare visual parameter gradients for identical images, full rollouts, and frame selections."""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from channel_reference import prepare
from method_pilot import HERE, ROOT, model_for
from protected_pixels import images, SIGReg
from sparse_frame_pair import PAIRS, patch_features, route


def downstream(m,f,u,reg):
    z = m.projector(f.flatten(0,1)).reshape(*f.shape[:2],-1)
    ac = m.action_encoder(u)
    p = m.predict(z[:,:3],ac)
    rolled = m.predict(torch.cat((z[:,:2],p[:,1:2]),1),ac)[:,-1]
    return ((p-z[:,1:]).square().mean()+(rolled-z[:,3]).square().mean())/2+.09*reg(z.transpose(0,1))


def assess(m,px,u,seed):
    f = patch_features(m,px.flatten(0,1)).reshape(*px.shape[:2],-1)
    reg = SIGReg(num_proj=128)
    torch.manual_seed(seed)
    cost = downstream(m,f,u,reg)
    d, = torch.autograd.grad(cost,f,retain_graph=True)
    pars = [p for p in m.encoder.parameters() if p.requires_grad]
    def grad(v):
        g = torch.autograd.grad(f,pars,v,retain_graph=True,allow_unused=True)
        return torch.cat([v.reshape(-1) for v in g if v is not None])
    exact = grad(d)
    gen = torch.Generator().manual_seed(seed+873)
    masks = torch.stack([PAIRS[torch.randperm(6,generator=gen)] for _ in px])
    scores = {}
    for mode in ("uniform","pooled","pair","stratified"):
        draws = masks
        if mode=="stratified":
            possible = torch.tensor([[0,2],[0,3],[1,2],[1,3]])
            draws = torch.stack([possible[torch.randperm(4,generator=gen)] for _ in px])
        mean = torch.zeros_like(exact)
        errors = []
        for pair in draws.transpose(0,1):
            out = route(f,pair,"uniform" if mode=="stratified" else mode)
            v, = torch.autograd.grad(out,f,d)
            if mode in ("pooled","pair"):
                torch.testing.assert_close(v.sum(1),d.sum(1),atol=1e-6,rtol=1e-5)
            g = grad(v)
            errors.append(float((g-exact).square().sum()))
            mean += g/len(draws[0])
        relative_bias = float((mean-exact).norm()/exact.norm())
        if mode!="pooled":
            assert relative_bias<5e-5,(mode,relative_bias)
        scores[mode] = {"mse":float(np.mean(errors)),"relative_mean_error":relative_bias}
    return {"scores":scores,"norm2":float(exact.square().sum()),
            "cotangent_sum_ratio":float(d.sum(1).square().sum()/d.square().sum())}


def run(task,models):
    x,u,ids,_,_ = prepare(task)
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        mean,sd = f["mean"],f["sd"]
    stats = json.loads((HERE/f"sadl-scale-{'tworoom' if task=='tworooms' else task}.json").read_bytes())
    raw = u.reshape(len(u),u.shape[1],5,-1).numpy()*sd+mean
    a_sadl = torch.tensor((raw-stats["mean"])/stats["std"],dtype=torch.float32).reshape_as(u)
    ms = {"native":model_for(task,u.shape[-1]//5),**models}
    rows = {}
    for name,m in ms.items():
        m.eval().requires_grad_(False)
        m.encoder.requires_grad_(True)
        records = []
        for seed in (137,1201):
            gen = torch.Generator().manual_seed(seed)
            ix = torch.randperm(len(x),generator=gen)[:4]
            t = torch.randint(3,(4,1),generator=gen)+torch.arange(4)
            frames = images(x[ix[:,None],t])
            if frames.shape[-2:]!=(224,224):
                frames = F.interpolate(frames.flatten(0,1),(224,224),mode="bilinear",align_corners=False,
                                       antialias=True).reshape(4,4,3,224,224)
            a = u if name=="native" else a_sadl
            row = assess(m,frames,a[ix[:,None],t[:,:3]],seed)
            row["ids"] = ids[ix].tolist()
            records.append(row)
        rows[name] = records
        gain = 100*(1-sum(v["scores"]["pair"]["mse"] for v in records)/
                    sum(v["scores"]["uniform"]["mse"] for v in records))
        print(task,name,round(gain,2),flush=True)
        (HERE/f"frame-pair-audit-{task}.json").write_text(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    ms = {}
    if "--sadl" in sys.argv:
        from sadl_transport import load,source
        src = source()
        ms = {str(seed):load(seed,src) for seed in (3072,3073,3074)}
    for task in (v for v in sys.argv[1:] if not v.startswith("--")):
        run(task,ms)
