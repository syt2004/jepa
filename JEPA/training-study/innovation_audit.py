"""Does an observable, already resolved prediction error predict the next LeWM error?"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "witness-study"
sys.path.insert(0, str(ROOT))
from prospective import model_for

TASKS = ("reacher", "pusht", "cube", "tworooms")


@torch.inference_mode()
def panel(task, split, model):
    with np.load(ROOT / split / task / "observations.npz") as data:
        z = torch.from_numpy(data["anchors"])
        u = torch.tensor((data["actions"]-data["mean"])/data["sd"],dtype=torch.float32).reshape(len(z),5,-1)
        ids = data["eps"].copy()
    if task=="pusht":
        ids //= 101
    a=model.action_encoder(u)
    def pred(start,end,actions=a):
        return model.predict(z[:,start:end+1],actions[:,start:end+1])[:,-1]
    out={}
    for j in (2,3,4):
        last=pred(j-2,j-1)
        current=pred(j-2,j)
        wrong=a.clone()
        wrong[:,j-1]=a[:,j]
        values=dict(target=z[:,j+1]-current,previous=z[:,j]-last,
                    movement=z[:,j]-z[:,j-1],persistence=z[:,j]-current,
                    swapped=z[:,j]-pred(j-2,j-1,wrong),state=z[:,j],
                    lag=z[:,j-1]-pred(j-2,j-2))
        for key,v in values.items():
            out.setdefault(key,[]).append(v.double().numpy())
    return ids,{k:np.stack(v,axis=1) for k,v in out.items()}


def fit(x,y):
    # Scalar coefficients across all coordinates, with a coordinate-specific fitted intercept.
    xm=x.mean(axis=(0,1))
    ym=y.mean(axis=(0,1))
    xc=(x-xm).reshape(-1,x.shape[-1])
    yc=(y-ym).reshape(-1)
    beta=np.linalg.lstsq(xc,yc,rcond=1e-8)[0]
    return beta,xm,ym


def features(data,names):
    return np.stack([data[k] for k in names],axis=-1)


def analyse(task):
    with np.load(ROOT/"timing"/task/"observations.npz") as f:
        model=model_for(task,len(f["sd"]))
    source,train=panel(task,"prospective",model)
    results={}
    probes={"residual":["previous"],"motion":["movement"],"wrong_action":["swapped"],
            "old_error":["lag"],"bias_controls":["state","movement","persistence"],
            "bias_controls_residual":["state","movement","persistence","previous"]}
    fits={k:fit(features(train,cols),train["target"]) for k,cols in probes.items()}
    groups_seen=set(source)
    for split in ("timing","replication"):
        ids,data=panel(task,split,model)
        assert not groups_seen.intersection(ids) and len(set(ids))==len(ids)
        groups_seen.update(ids)
        y=data["target"]
        avg=lambda v:np.mean(v**2,axis=(1,2))
        errors={"native":avg(y),"intercept":avg(y-train["target"].mean(axis=(0,1)))}
        for k,cols in probes.items():
            beta,xm,ym=fits[k]
            guess=(features(data,cols)-xm)@beta+ym
            errors[k]=avg(y-guess)
            if k=="residual":
                errors["foreign_episode"]=avg(y-np.roll(guess,1,axis=0))
        results[split]={"groups":ids.tolist(),"mse":{k:v.tolist() for k,v in errors.items()}}
    return {"coefficients":{k:v[0].tolist() for k,v in fits.items()},"splits":results}


def summarize(result):
    rng=np.random.default_rng(420391)
    for split,sets in (("timing",["timing"]),("replication",["replication"]),("all",["timing","replication"])):
        tables=[result["splits"][s]["mse"] for s in sets]
        weights=np.hstack([np.vstack([np.ones(len(t["native"])),rng.multinomial(len(t["native"]),np.full(len(t["native"]),1/len(t["native"])),4000)]) for t in tables])
        def totals(k):
            return weights@np.concatenate([t[k] for t in tables])
        def gain(before,after):
            r=1-totals(after)/totals(before)
            return [r[0],*np.quantile(r[1:],[.025,.975])]
        result.setdefault("estimates",{})[split]={k:gain("native",k) for k in tables[0] if k!="native"}
        result["estimates"][split]["extra_over_controls"]=gain("bias_controls","bias_controls_residual")
        result["estimates"][split]["own_over_foreign"]=gain("foreign_episode","residual")


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in TASKS:
        result=analyse(task)
        summarize(result)
        (HERE/f"innovation-{task}.json").write_text(json.dumps(result,allow_nan=False))
        print(task,result["estimates"]["all"],flush=True)
