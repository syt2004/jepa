"""Train competing estimators on paired observations and evaluate at a fixed wall-clock budget."""
import json
import sys
from time import perf_counter

import numpy as np
import torch

from channel_reference import prepare, evaluate
from dropout_credit_pixels import setup
from method_pilot import HERE
from protected_pixels import images, resize, SIGReg
from sparse_rollout_cached import loss as native
from terminal_blend import loss as blend_loss


SEEDS = (1607,3449,7127,8893)
MODES = ("full","teacher_half","routed","choice","gap","single")
BUDGET = 2.4


def run(task,fixed=False):
    px,u,ids,held,bank = prepare(task)
    x = resize(px)
    reg = SIGReg(num_proj=128)
    modes = ("full","blend","gap") if fixed else MODES
    rows = {mode:[] for mode in modes}
    for seed in SEEDS:
        models, optimizers = {}, {}
        for mode in modes:
            torch.manual_seed(seed)
            models[mode] = setup(u.shape[-1])
            optimizers[mode] = torch.optim.AdamW(models[mode].parameters(),lr=4e-4,weight_decay=.001)
        data = torch.Generator().manual_seed(seed+89)
        order = torch.Generator().manual_seed(seed+661)
        times = {mode:0. for mode in modes}
        count = {mode:0 for mode in modes}
        j = 0
        while (j<32 if fixed else min(times.values())<BUDGET):
            ix = torch.randperm(64,generator=data)[:16]
            tt = torch.randint(3,(16,1),generator=data)+torch.arange(4)
            perm = torch.randperm(16,generator=data)
            for pos in torch.randperm(len(modes),generator=order).tolist():
                mode = modes[pos]
                if not fixed and times[mode]>=BUDGET:
                    continue
                m,opt = models[mode],optimizers[mode]
                m.train()
                m.predictor.eval()
                m.pred_proj.eval()
                torch.manual_seed(seed*1103+j)
                start = perf_counter()
                z = m.encode({"pixels":images(x[ix[:,None],tt])})["emb"]
                raw = u[ix[:,None],tt[:,:3]]
                if mode=="single":
                    risk = (m.predict(z[:,:3],m.action_encoder(raw))-z[:,1:]).square().mean()
                elif mode in ("gap","choice","blend"):
                    samples = perm[:2] if mode=="gap" else perm[:12]
                    risk = blend_loss(m,z,raw,samples,mode)/2
                else:
                    samples = perm[:8] if mode=="teacher_half" else perm[:4]
                    risk = native(m,z,raw,samples,mode.split("_")[0])/2
                torch.manual_seed(seed*73+j)
                total = risk+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                times[mode] += perf_counter()-start
                count[mode] += 1
            j += 1
        for mode in modes:
            m = models[mode].eval()
            metrics = evaluate(m,bank)
            with torch.no_grad():
                z = m.encode({"pixels":images(x[64:,:4])})["emb"]
                ac = m.action_encoder(u[64:,:3])
                first = m.predict(z[:,:3],ac)
                end = m.predict(torch.cat((z[:,:2],first[:,1:2]),1),ac)[:,-1]
                metrics["end_error"] = (end-z[:,3]).double().square().mean(1).tolist()
                metrics["motion"] = (z[:,2]-z[:,3]).double().square().mean(1).tolist()
            metrics.update(seconds=times[mode],updates=count[mode])
            rows[mode].append(metrics)
        print(task,seed,count,flush=True)
    record = {"seeds":SEEDS,"modes":modes,"budget_seconds":None if fixed else BUDGET,"train":ids[:64].tolist(),
              "held":ids[64:].tolist(),"starts":held.tolist(),"rows":rows}
    prefix = "terminal-correction-pilot" if fixed else "rollout-budget-pilot"
    (HERE/f"{prefix}-{task}.json").write_text(json.dumps(record,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for name in (s for s in sys.argv[1:] if not s.startswith("--")):
        run(name,"--fixed" in sys.argv)
