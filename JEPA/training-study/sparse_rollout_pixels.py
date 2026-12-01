"""Paired pixel-level SGD/AdamW pilots, including exact gradient checks early in learning."""
import json
import sys

import numpy as np
import torch

from channel_reference import prepare, evaluate
from dropout_credit_pixels import setup
from method_pilot import HERE
from protected_pixels import images, resize, SIGReg
from sparse_rollout_step import loss


def run(task):
    px,u,ids,held,bank = prepare(task)
    x = resize(px)
    reg = SIGReg(num_proj=128)
    modes = ("full","zero","teacher","routed")
    rows = {mode:[] for mode in modes}
    diagnostic = []
    for seed in (523,1537,3929):
        signatures = []
        for mode in modes:
            torch.manual_seed(seed)
            m = setup(u.shape[-1])
            opt = torch.optim.AdamW(m.parameters(),lr=4e-4,weight_decay=.001)
            gen = torch.Generator().manual_seed(seed+791)
            for j in range(33):
                ix = torch.randperm(64,generator=gen)[:12]
                tt = torch.randint(3,(12,1),generator=gen)+torch.arange(4)
                groups = torch.randperm(len(ix),generator=gen).chunk(4)
                m.train()
                m.predictor.eval()
                m.pred_proj.eval()
                torch.manual_seed(50177*seed+j)
                raw = u[ix[:,None],tt[:,:3]]
                z = m.encode({"pixels":images(x[ix[:,None],tt])})["emb"]
                if mode=="full" and j in (0,16,32):
                    # Compare derivatives on exactly the same forward realization.
                    def grad(which,group):
                        pars = [p for p in m.parameters() if p.requires_grad]
                        v = torch.autograd.grad(loss(m,z,raw,group,which),pars,
                                                retain_graph=True,allow_unused=True)
                        return torch.cat([g.reshape(-1) for g in v if g is not None])
                    exact = grad("full",groups[0])
                    errors = {}
                    for which in modes[1:]:
                        draws = torch.stack([grad(which,g) for g in groups])
                        bias = float((draws.mean(0)-exact).norm()/exact.norm())
                        assert bias<5e-5,(task,j,which,bias)
                        errors[which] = float((draws-exact).square().sum(1).mean())
                    diagnostic.append({"seed":seed,"step":j,"squared_errors":errors})
                if j==32:
                    break
                risk = loss(m,z,raw,groups[0],mode)/2
                torch.manual_seed(seed*139+j)
                total = risk+.09*reg(z.transpose(0,1))
                opt.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            m.eval()
            metrics = evaluate(m,bank)
            with torch.no_grad():
                xx = images(x[64:,:4])
                zz = m.encode({"pixels":xx})["emb"]
                ac = m.action_encoder(u[64:,:3])
                first = m.predict(zz[:,:3],ac)
                end = m.predict(torch.cat((zz[:,:2],first[:,1:2]),1),ac)[:,-1]
                # Compare the function in common output coordinates across paired starts.
                signature = torch.cat((zz[:,3],end),1)
                signatures.append(signature)
                metrics["paired_full_deviation"] = float((signature-signatures[0]).square().mean())
                metrics["held_mse_over_motion"] = float((end-zz[:,3]).square().sum()/
                                                      (zz[:,3]-zz[:,2]).square().sum().clamp_min(1e-12))
            rows[mode].append(metrics)
    result = {"seeds":[523,1537,3929],"fit":ids[:64].tolist(),"logs":ids[64:].tolist(),
              "physical":held.tolist(),"updates":32,"diagnostic":diagnostic,"results":rows}
    (HERE/f"sparse-rollout-pixels-{task}.json").write_text(json.dumps(result,allow_nan=False))
    print(task,{k:round(np.mean([v["paired_full_deviation"] for v in vals]),4)
                for k,vals in rows.items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
