"""Can a frozen model identify the recorded command to a real target frame?

The sensitive subspace uses only the preceding command and is common to
all nine candidates. No alternative outcome labels or physical success claims.
"""
from transport_audit import HERE, ROOT, TASKS,model_for,local_basis,orthoproject
import itertools
import json
import sys
import numpy as np
import torch


def run(task):
    with np.load(HERE/f"fresh-{task}.npz") as p:
        z=torch.from_numpy(p["anchors"])
        n=len(z)
        u=torch.tensor((p["actions"]-p["mean"])/p["sd"],dtype=torch.float32).reshape(n,5,-1)
    m=model_for(task,u.shape[-1]//5).requires_grad_(False)
    ac=m.action_encoder(u)
    probes=torch.randn(24,192,generator=torch.Generator().manual_seed(711903))
    rows=[]
    for j in (2,3):
        actual=z[:,j]
        wrong_context=torch.cat((ac[:,j-2:j],ac[:,j-1:j]),dim=1)
        def advance(x):
            return m.predict(torch.cat([z[:,j-2:j],x[:,None]],dim=1),wrong_context)[:,-1]
        basis=local_basis(advance,actual,probes)
        with torch.no_grad():
            e=m.predict(z[:,j-2:j],ac[:,j-2:j])[:,-1]-actual
            hi=orthoproject(e,basis)
            lo=e-hi
            power=torch.minimum(hi.square().sum(-1,keepdim=True),lo.square().sum(-1,keepdim=True))
            distances=torch.cdist(u[:,j],u[:,j])
            distances.fill_diagonal_(float("inf"))
            idx=torch.cat([torch.arange(n)[:,None],distances.topk(8,largest=False).indices],dim=1)
            actions=torch.cat((ac[:,None,j-2:j].expand(n,9,-1,-1),ac[idx,j][:,:,None]),dim=2).flatten(0,1)
            stats={}
            for label,v in (("sensitive",hi),("complement",lo)):
                edit=v*(1-(1-power/v.square().sum(-1,keepdim=True).clamp_min(1e-12)).clamp_min(0).sqrt())
                context=torch.cat([z[:,j-2:j],(actual+e-edit)[:,None]],dim=1)[:,None].expand(n,9,-1,-1).flatten(0,1)
                pred=m.predict(context,actions)[:,-1].reshape(n,9,-1)
                costs=(pred-z[:,None,j+1]).square().mean(-1)
                stats[label]=(costs[:,1:]>costs[:,:1]).float().mean(-1).numpy()
            rows.append(stats)
    rates={k:np.stack([r[k] for r in rows]).mean(0) for k in rows[0]}
    diff=rates["sensitive"]-rates["complement"]
    boot=np.random.default_rng(64217).multinomial(n,np.full(n,1/n),8000)@diff/n
    result={"n":n,"pair_accuracy":{k:float(v.mean()) for k,v in rates.items()},
            "difference":[float(diff.mean()),*np.quantile(boot,[.025,.975]).tolist()]}
    (HERE/f"action-choice-{task}.json").write_text(json.dumps(result))
    print(task,result,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in sys.argv[1:] or TASKS:
        run(t)
