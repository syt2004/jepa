"""Fixed elapsed-time comparison of two-frame encoder gradients on raw image clips."""
import json
import sys
from time import perf_counter

import torch

from channel_reference import evaluate, prepare
from dropout_credit_pixels import setup, objective
from method_pilot import HERE
from protected_pixels import images, resize, SIGReg
from sparse_frame_pair import encode, PAIRS


def run(task):
    px, u, ids, held, bank = prepare(task)
    x = resize(px[:64])
    modes = ("full", "uniform", "pair", "pooled", "half_batch")
    seeds = (1607, 3449, 7127, 8893)
    scores = {mode: [] for mode in modes}
    reg = SIGReg(num_proj=128)
    for seed in seeds:
        models, optimizers = {}, {}
        for mode in modes:
            torch.manual_seed(seed)
            models[mode] = setup(u.shape[-1]).train()
            optimizers[mode] = torch.optim.AdamW(models[mode].parameters(),lr=4e-4,weight_decay=.001)
        elapsed = dict.fromkeys(modes, 0.)
        steps = dict.fromkeys(modes, 0)
        data = torch.Generator().manual_seed(seed+89)
        order = torch.Generator().manual_seed(seed+661)
        step = 0
        while min(elapsed.values()) < 2.4:
            ix = torch.randperm(64,generator=data)[:16]
            times = torch.randint(3,(16,1),generator=data)+torch.arange(4)
            mask = PAIRS[torch.randint(6,(16,),generator=data)]
            for k in torch.randperm(len(modes),generator=order).tolist():
                mode = modes[k]
                if elapsed[mode] >= 2.4:
                    continue
                start = perf_counter()
                n = 8 if mode=="half_batch" else 16
                m, opt = models[mode], optimizers[mode]
                px_batch = images(x[ix[:n,None],times[:n]])
                z = encode(m,px_batch,mask[:n],"full" if mode=="half_batch" else mode)
                ac = m.action_encoder(u[ix[:n,None],times[:n,:3]])
                torch.manual_seed(seed*1103+step)
                loss = objective(m,z,ac,"two_step")
                torch.manual_seed(seed*73+step)
                loss = loss+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                elapsed[mode] += perf_counter()-start
                steps[mode] += 1
            step += 1
        for mode in modes:
            result = evaluate(models[mode].eval(),bank)
            result.update(seconds=elapsed[mode],updates=steps[mode])
            scores[mode].append(result)
        print(task,seed,steps,flush=True)
    record = dict(seeds=seeds,train=ids[:64].tolist(),starts=held.tolist(),rows=scores,budget_seconds=2.4)
    (HERE/f"frame-pair-pilot-{task}.json").write_text(json.dumps(record,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
