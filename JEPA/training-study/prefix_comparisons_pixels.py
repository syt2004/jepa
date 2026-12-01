"""Matched small scratch trials on raw logs, including an exchanged-geometry control."""
import json
import sys

import numpy as np
import torch

from channel_reference import prepare
from elapsed_action_pilot import assess
from method_pilot import HERE
from prefix_comparisons import equivalent, predict_three, turn_loss
from protected_pixels import SIGReg, images, make_model, resize


def run(task,turn=False,confirm=False):
    px,u,ids,held,bank = prepare(task)
    x = resize(px[:64])
    del px
    seeds = (1297,2197,3527)
    modes = ("turn","turn_wrong") if turn else ("ordinary","equivalent","wrong_geometry","exact")
    if confirm:
        from action_frame_coordinates import run as render
        held,frames,_,goals,commands,dist = render(task,True,set(ids)|set(held),return_images=True)
        cmd = torch.from_numpy(commands)
        bank = (resize(torch.from_numpy(frames)[:,None]),cmd[:,0,:1],cmd[0,:,1],
                resize(torch.from_numpy(goals)),torch.from_numpy(dist))
        torch.testing.assert_close(cmd[:,:,1],cmd[:1,:,1].expand_as(cmd[:,:,1]))
        torch.testing.assert_close(cmd[:,:,0],cmd[:,:1,0].expand_as(cmd[:,:,0]))
        held = np.asarray(held)
        seeds = (3461,5507,8627)
        modes = ("ordinary","turn","turn_wrong","cosine","equivalent")
    reg = SIGReg(num_proj=128)
    rows = {mode:[] for mode in modes}
    for seed in seeds:
        for mode in modes:
            torch.manual_seed(seed)
            m = make_model(u.shape[-1]).train()
            opt = torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            gen = torch.Generator().manual_seed(seed+51)
            zeros = []
            for j in range(48):
                ix = torch.randperm(64,generator=gen)[:16]
                ti = torch.randint(3,(16,1),generator=gen)+torch.arange(4)
                raw = u[ix[:,None],ti[:,:3]]
                z = m.encode({"pixels":images(x[ix[:,None],ti])})["emb"]
                y = z[:,1:].detach()
                factual = m.predict(z[:,:3],m.action_encoder(raw))
                pred = predict_three(m,z,raw)
                target = y
                if mode=="wrong_geometry":
                    other = y.roll(1,0)
                    projected, scale = equivalent(other+(pred.detach()-y),other)
                    target = y+(projected-other)
                elif mode in ("equivalent","exact"):
                    target, scale = equivalent(pred,y,mode)
                if mode=="equivalent":
                    zeros.append((scale==0).double().mean().item())
                torch.manual_seed(seed*251+j)
                aux = (pred-target).square().mean()
                if mode=="turn":
                    aux = turn_loss(pred,y)
                elif mode=="turn_wrong":
                    other = y.roll(1,0)
                    aux = turn_loss(other+pred-y,other)
                elif mode=="cosine":
                    v = (pred-pred.mean(1,keepdim=True)).flatten(1)
                    w = (y-y.mean(1,keepdim=True)).flatten(1)
                    norm = v.norm(dim=1,keepdim=True)
                    diff = v/norm.clamp_min(1e-12)-torch.nn.functional.normalize(w)
                    aux = (norm.detach().flatten().square()*diff.square().mean(1)).mean()
                loss = (factual-z[:,1:]).square().mean()+aux+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            r = assess(m,bank)
            r["zero_scale_fraction"] = float(np.mean(zeros)) if zeros else None
            rows[mode].append(r)
    out = dict(seeds=seeds,train=ids[:64].tolist(),held=held.tolist(),steps=48,rows=rows)
    tag = "confirm" if confirm else "turn" if turn else "pixels"
    (HERE/f"prefix-comparisons-{tag}-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in (v for v in sys.argv[1:] if not v.startswith("--")):
        run(task,"--turn" in sys.argv,"--confirm" in sys.argv)
