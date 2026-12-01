"""Check whether a discrepancy in short scratch runs persists in mature deployed predictors."""
import json

import torch

from forecast_rotation import training_data
from method_pilot import HERE,model_for


@torch.no_grad()
def measure(task):
    ids,z,u=training_data(task,set())
    m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
    out={"ratio":[],"velocity_cosine":[],"residual_shared_time":[]}
    for t in range(z.shape[1]-3):
        state=z[:,t:t+3]
        dx=(z[:,t+1:t+4]-state).double()
        pred=(m.predict(state,m.action_encoder(u[:,t:t+3]))-state).double()
        norm=dx.flatten(1).norm(dim=1)
        ok=norm>1e-6
        pr=pred.flatten(1).norm(dim=1)
        ratio=pr[ok]/norm[ok]
        resid=pred-dx
        share=3*resid.mean(1).square().sum(1)/resid.square().sum((1,2)).clamp_min(1e-20)
        cos=(pred*dx).sum((1,2))/(pr*norm).clamp_min(1e-20)
        for tag,v in (("ratio",ratio),("velocity_cosine",cos[ok]),("residual_shared_time",share[ok])):
            out[tag].extend(v.tolist())
    return {"ids":ids.tolist(),"windows":out}


if __name__=="__main__":
    torch.set_num_threads(2)
    r={k:measure(k) for k in ("reacher","pusht","cube","tworooms")}
    (HERE/"spatial-motion-scale.json").write_text(json.dumps(r,allow_nan=False))
