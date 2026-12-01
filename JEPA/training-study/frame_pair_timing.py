"""Time a full update at checkpoint resolution, including all frames and both predictor calls."""
import json
import statistics
from time import perf_counter

import torch
import torch.nn.functional as F

from channel_reference import prepare
from dropout_credit_pixels import objective
from method_pilot import HERE, model_for
from protected_pixels import images, SIGReg
from sparse_frame_pair import encode, PAIRS


def run():
    torch.set_num_threads(2)
    task = "reacher"
    x,u,*_ = prepare(task)
    px = images(x[:4,:4])
    if px.shape[-2:]!=(224,224):
        px = F.interpolate(px.flatten(0,1),(224,224),mode="bilinear",align_corners=False,
                           antialias=True).reshape(4,4,3,224,224)
    model = model_for(task,u.shape[-1]//5).train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-5)
    reg = SIGReg(num_proj=128)
    modes = ("full","uniform","pair")
    times = {mode:[] for mode in modes}
    rng = torch.Generator().manual_seed(772)
    for block in range(9):
        pair = PAIRS[torch.randint(6,(4,),generator=rng)]
        for k in torch.randperm(3,generator=rng).tolist():
            mode = modes[k]
            start = perf_counter()
            z = encode(model,px,pair,mode)
            risk = objective(model,z,model.action_encoder(u[:4,:3]),"two_step")
            loss = risk+.09*reg(z.transpose(0,1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            elapsed = perf_counter()-start
            if block>=2:
                times[mode].append(elapsed)
    result = dict(task=task,resolution=224,batch=4,device="CPU",times=times,
                  medians={k:statistics.median(s) for k,s in times.items()})
    (HERE/"frame-pair-timing.json").write_text(json.dumps(result,allow_nan=False))
    print(result["medians"],flush=True)


if __name__=="__main__":
    run()
