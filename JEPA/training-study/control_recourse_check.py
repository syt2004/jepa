"""Re-evaluate a predicted compensation with the nonlinear native predictor at held-out starts."""
import json
import sys

import torch

from lost_partial_goal import terminal
from method_pilot import HERE, model_for, panel


@torch.no_grad()
def run(task):
    z, raw, ids = panel(task, HERE/f"fresh-{task}.npz")
    model = model_for(task, raw.shape[-1]//5).eval().requires_grad_(False)
    dim = raw.shape[-1]//5
    axes = torch.eye(dim).repeat(1,5) * .1
    out = {"ids":ids.tolist(), "windows":[]}
    for t in range(3):
        h = z[:,t:t+3]
        a = raw[:,t:t+3]
        mid = model.predict(h[:,:2],model.action_encoder(a[:,:2]))[:,-1:]
        ctx = torch.cat((h[:,:2],mid),1)
        def predict(delta):
            act = a.clone()
            act[:,-1] += delta
            return terminal(model,ctx,model.action_encoder(act))
        zero = torch.zeros_like(a[:,-1])
        clean = terminal(model,h,model.action_encoder(a))
        drift = predict(zero)-clean
        b = torch.stack([(predict(axis)-predict(-axis))/.2 for axis in axes],-1)
        proposal = -torch.linalg.pinv(b,rtol=1e-4) @ drift.unsqueeze(-1)
        proposal = proposal.squeeze(-1)
        radius = proposal.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        move = proposal * (.25/radius).clamp(max=1)
        wrong = torch.nn.functional.normalize(move.roll(1,0),dim=-1)*move.norm(dim=-1,keepdim=True)
        err = lambda v: v.square().sum(-1).tolist()
        row = {"raw":err(drift),"proposal_norm":radius.squeeze(-1).tolist(),
               "linear":err(drift+(b@move.unsqueeze(-1)).squeeze(-1))}
        for label,value in (("matched",move),("swapped",wrong),("opposite",-move)):
            row[label] = err(predict(value.repeat(1,5))-clean)
        out["windows"].append(row)
    (HERE/f"control-recourse-check-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,len(ids),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
