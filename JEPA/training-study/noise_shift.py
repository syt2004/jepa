"""Isolate predictor dropout from the last BatchNorm with fixed image latents and weights."""
import json
import numpy as np
import torch
from innovation_audit import HERE, ROOT, TASKS, model_for


@torch.inference_mode()
def panel(m,task,s):
    with np.load(ROOT/s/task/"observations.npz") as f:
        z=torch.from_numpy(f["anchors"])
        u=torch.tensor((f["actions"]-f["mean"])/f["sd"],dtype=torch.float32).reshape(len(z),5,-1)
    a=m.action_encoder(u)
    def windows(v):
        return torch.stack([v[:,j:j+3] for j in range(3)],dim=1).flatten(0,1)
    return windows(z),windows(a),windows(z[:,1:])


def hidden(m,p,noise):
    m.predictor.train(noise)
    return m.pred_proj.net[0](m.predictor(*p[:2]))


def moments(x):
    x=x.flatten(0,-2)
    return x.mean(0),x.var(0,unbiased=False)


def decode(m,h,stats):
    bn,gelu,out=m.pred_proj.net[1:]
    mu,var=stats
    return out(gelu((h-mu)*(bn.weight/torch.sqrt(var+bn.eps))+bn.bias))


@torch.inference_mode()
def run(task):
    with np.load(ROOT/"timing"/task/"observations.npz") as f:
        m=model_for(task,len(f["sd"]))
    train=panel(m,task,"prospective")
    bn=m.pred_proj.net[1]
    original=(bn.running_mean,bn.running_var)
    clean=moments(hidden(m,train,False))
    draws=[moments(hidden(m,train,True)) for _ in range(8)]
    mean=torch.stack([v[0] for v in draws]).mean(0)
    noisy=(mean,torch.stack([v[1]+(v[0]-mean).square() for v in draws]).mean(0))
    rows={}
    for s in ("timing","replication"):
        p=panel(m,task,s)
        h=hidden(m,p,False)
        outs={k:decode(m,h,stats) for k,stats in (("original",original),("clean",clean),("noisy",noisy))}
        torch.testing.assert_close(outs["original"],m.predict(*p[:2]),atol=4e-5,rtol=1e-4)
        draws=[decode(m,hidden(m,p,True),original) for _ in range(16)]
        outs["mc"]=torch.stack(draws).mean(0)
        mats={k:(v[:,-1]-p[2][:,-1]).double().square().mean(-1).reshape(-1,3).mean(1).tolist() for k,v in outs.items()}
        rows[s]=mats
    def diff(a,b):
        return 1-sum(v[a].sum() for v in dat)/sum(v[b].sum() for v in dat)
    dat=[{k:np.array(v) for k,v in tab.items()} for tab in rows.values()]
    result=dict(splits=rows,gains={k:diff(k,"original") for k in ("clean","noisy","mc")},
                estimated_noise_inflation=float((noisy[1]/clean[1]).median()),
                registered_inflation=float((original[1]/clean[1]).median()))
    (HERE/f"noise-{task}.json").write_text(json.dumps(result))
    print(task,result["gains"],result["estimated_noise_inflation"],result["registered_inflation"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.manual_seed(72193)
    for task in TASKS:
        run(task)
