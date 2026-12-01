"""Test separately estimated prefix means and a pooled bias on identical transitions."""
from innovation_audit import HERE, ROOT, TASKS, model_for
import json
import numpy as np
import torch


@torch.inference_mode()
def errors(task,split,m):
    with np.load(ROOT/split/task/"observations.npz") as f:
        z=torch.from_numpy(f["anchors"])
        u=torch.tensor((f["actions"]-f["mean"])/f["sd"],dtype=torch.float32).reshape(len(z),5,-1)
    ac=m.action_encoder(u)
    return torch.stack([torch.stack([z[:,j+1]-m.predict(z[:,j-k+1:j+1],ac[:,j-k+1:j+1])[:,-1]
                        for k in (1,2,3)],dim=1) for j in (2,3,4)],dim=1).double().numpy()


if __name__=="__main__":
    torch.set_num_threads(2)
    out={}
    for task in TASKS:
        with np.load(ROOT/"timing"/task/"observations.npz") as f:
            model=model_for(task,len(f["sd"]))
        fit=errors(task,"prospective",model).mean(axis=(0,1))
        test=np.concatenate([errors(task,s,model) for s in ("timing","replication")])
        scores={}
        for name,means in (("pooled",fit.mean(0)),("own",fit),("reversed",fit[::-1])):
            scores[name]=(1-((test-means)**2).mean(axis=(0,1,3))/(test**2).mean(axis=(0,1,3))).tolist()
        scores["pooled_fraction"]=float(np.mean(fit.mean(0)**2)/np.mean(fit**2))
        out[task]=scores
    (HERE/"prefix-bias.json").write_text(json.dumps(out,indent=2))
    print(out)
