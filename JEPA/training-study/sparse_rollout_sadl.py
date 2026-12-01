"""Test the two-step gradient estimate on the authors' four-task SADL checkpoints."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE
from sadl_transport import images, load, source
from sparse_rollout_step import loss


def run(task,models):
    x,raw,ids = images(task)
    ix = np.random.default_rng(61297).permutation(len(ids))[:48]
    assert len(ix)==48
    stats = json.loads((HERE/f"sadl-scale-{'tworoom' if task=='tworooms' else task}.json").read_bytes())
    actions = torch.tensor((raw[ix]-stats["mean"])/stats["std"],dtype=torch.float32).reshape(len(ix),5,-1)[:,:3]
    out = {"ids":ids[ix].tolist(),"seeds":{}}
    for seed,model in models.items():
        with torch.no_grad():
            codes = []
            for sel in np.array_split(ix,8):
                px = torch.from_numpy(x[sel,:4]).permute(0,1,4,2,3).float()/255
                px = (px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
                codes.append(model.encode({"pixels":px})["emb"])
            z = torch.cat(codes)
        pars = [p for p in model.parameters() if p.requires_grad]
        rows = []
        for idx in torch.arange(len(ix)).chunk(3):
            def grad(mode,subset):
                g = torch.autograd.grad(loss(model,z[idx],actions[idx],subset,mode),pars)
                return torch.cat([v.reshape(-1) for v in g])
            groups = torch.arange(len(idx)).reshape(4,-1)
            ref = grad("full",groups[0])
            row = {}
            teacher_error = None
            for mode in ("zero","teacher","routed"):
                draws = torch.stack([grad(mode,b) for b in groups])
                bias = float((draws.mean(0)-ref).norm()/ref.norm())
                assert bias<3e-5,(task,seed,bias)
                error = draws-ref
                row[mode] = float(error.square().sum(1).mean())
                if mode=="teacher":
                    teacher_error = error
                if mode=="routed":
                    credit = error-teacher_error
                    row["credit_energy"] = float(credit.square().sum(1).mean())
                    row["improvement_slope"] = float(-(credit*teacher_error).sum(1).mean())
            rows.append(row)
        beta = max(0,min(1,sum(r["improvement_slope"] for r in rows[:2])/
                           max(sum(r["credit_energy"] for r in rows[:2]),1e-20)))
        test = rows[2]
        test["calibrated_coefficient"] = beta
        test["calibrated_error"] = (test["teacher"]-2*beta*test["improvement_slope"]
                                     +beta**2*test["credit_energy"])
        out["seeds"][seed] = rows
    (HERE/f"sparse-rollout-sadl-holdout-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,{k:round(100*(1-vs[2]["calibrated_error"]/vs[2]["teacher"]),2)
                for k,vs in out["seeds"].items()},flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    src = source()
    models = {seed:load(seed,src) for seed in (3072,3073,3074) if (HERE/f"sadl-{seed}.verified").is_file()}
    assert models
    for model in models.values():
        for module in (model.shared_core,model.predictor,model.action_encoder,model.pred_proj):
            module.requires_grad_(True)
    for task in sys.argv[1:]:
        run(task,models)
