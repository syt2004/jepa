"""Fit recorded path scores with no CEM labels; predict on untouched episodes."""
import hashlib
import json
import sys

import numpy as np
import torch

from timing import HERE,model_for,path_score


def features(model,start,goal,actions):
    path=start[:,None]
    enc=model.action_encoder(actions)
    for k in range(5):
        span=slice(max(0,k-2),k+1)
        path=torch.cat((path,model.predict(path[:,span],enc[:,span])[:,-1:]),dim=1)
    bridge=path+torch.linspace(0,1,6)[None,:,None]*(goal-path[:,-1])[:,None]
    snap=torch.cat((path[:,:-1],goal[:,None]),dim=1)
    blocks=actions.reshape(len(start),5,5,-1).sum(2)
    acc=torch.cat((torch.zeros_like(blocks[:,:1]),blocks.cumsum(1)),dim=1)
    return np.array([[path_score(a)[0],path_score(b)[0],path_score(c)[0],*path_score(d)[1:3]]
                     for a,b,c,d in zip(snap,bridge,path,acc)])


@torch.inference_mode()
def run(task):
    torch.set_num_threads(1)
    folder=HERE/"timing"/task
    out=folder/"surrogate.json"
    if out.exists() or (folder/"cem-physics.json").exists():
        raise FileExistsError("Feasibility test must be frozen before outcomes")
    inputs=[]
    for i,dataset in enumerate((HERE/"prospective"/task,folder)):
        with np.load(dataset/"observations.npz") as data:
            a=data["actions"]
            controls=torch.tensor((a-data["mean"])/data["sd"],dtype=torch.float32).reshape(len(a),5,-1)
            if i==0:
                model=model_for(task,a.shape[-1])
                labels=np.array([path_score(z)[0] for z in torch.from_numpy(data["anchors"])])
                old=set(data["eps"])
            else:
                assert not old.intersection(data["eps"])
            inputs.append(features(model,torch.from_numpy(data["start"]),torch.from_numpy(data["goal"]),controls))
    train,test=inputs
    mean,sd=train.mean(0),np.maximum(train.std(0),1e-6)
    x=(train-mean)/sd
    weights=np.linalg.solve(x.T@x+.1*len(x)*np.eye(x.shape[1]),x.T@((labels-labels.mean())/labels.std()))
    predicted=((test-mean)/sd)@weights*labels.std()+labels.mean()
    content=json.dumps([dict(q=i,score=float(s)) for i,s in enumerate(predicted)],indent=2).encode()
    out.write_bytes(content)
    (folder/"surrogate-sha256.txt").write_text(hashlib.sha256(content).hexdigest())


if __name__=="__main__":
    run(sys.argv[1])
