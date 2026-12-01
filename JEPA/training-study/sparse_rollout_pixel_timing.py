"""Paired timings from resident original images through encoder, regularizer and AdamW."""
import json
import sys
from time import perf_counter

import numpy as np
import torch

from channel_reference import prepare
from dropout_credit_pixels import setup
from method_pilot import HERE
from protected_pixels import images, resize, SIGReg
from sparse_rollout_cached import loss


def run(task):
    px,u,*_ = prepare(task)
    x = resize(px[:64])
    modes = ("full","teacher","routed")
    models, opts = {}, {}
    for mode in modes:
        torch.manual_seed(561)
        models[mode] = setup(u.shape[-1])
        opts[mode] = torch.optim.AdamW(models[mode].parameters(),lr=4e-4,weight_decay=.001)
    reg = SIGReg(num_proj=128)
    gen = torch.Generator().manual_seed(9451)
    elapsed = {mode:[] for mode in modes}
    for step in range(34):
        ix = torch.randperm(64,generator=gen)[:12]
        t = torch.randint(3,(12,1),generator=gen)+torch.arange(4)
        subset = torch.randperm(12,generator=gen)[:3]
        for i in torch.randperm(3,generator=gen).tolist():
            name = modes[i]
            m,opt = models[name],opts[name]
            m.train()
            m.predictor.eval()
            m.pred_proj.eval()
            torch.manual_seed(519+step)
            start = perf_counter()
            z = m.encode({"pixels":images(x[ix[:,None],t])})["emb"]
            risk = loss(m,z,u[ix[:,None],t[:,:3]],subset,name)/2
            total = risk+.09*reg(z.transpose(0,1))
            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            elapsed[name].append(perf_counter()-start)
    keep = {k:v[4:] for k,v in elapsed.items()}
    (HERE/f"sparse-rollout-pixel-timing-{task}.json").write_text(json.dumps(keep,allow_nan=False))
    print(task,{k:round(1000*np.median(v),2) for k,v in keep.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
