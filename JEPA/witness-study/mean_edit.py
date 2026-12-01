"""Fresh, frozen test of a common mean CEM edit from independent logged queries."""
import hashlib
import json
import sys

import numpy as np
import torch

from center_contrast import cases, score_actions
from data import read
from equal_source import ARMS, DEST, OUT, ROOT, TASKS, group, load, make_pairs, model_for, old_paths
import plan_probability as planning

FOLDER=ROOT/"mean-edit"
SEEDS=(932307,569219)


def sample(task):
    p=FOLDER/task
    p.mkdir(exist_ok=True)
    if (p/"test.npz").is_file():
        return
    t=TASKS.index(task)
    meta=load(OUT/f"teacher-{task}.json")
    excluded={r["group"] for r in meta["rows"]}
    excluded.update(group(task,np.array([r["episode"] for r in meta["natural"]])))
    old=set()
    for folder in old_paths(task):
        with np.load(folder/"observations.npz") as z:
            old.update(z["eps"])
    for folder in (ROOT/"probability",ROOT/"support-holdout",DEST):
        with np.load(folder/task/"test.npz") as z:
            excluded.update(group(task,z["eps"]))
            old.update(z["eps"])
    def select(lengths):
        ids=np.flatnonzero(lengths>=26)
        ids=ids[~np.isin(ids,list(old)) & ~np.isin(group(task,ids),list(excluded))]
        gs=group(task,ids)
        rng=np.random.default_rng(174283+t)
        pool=np.unique(gs)
        if task=="pusht":
            assert len(pool)==17
        chosen=rng.choice(pool,17 if task=="pusht" else 24,replace=False)
        return np.array([rng.choice(ids[gs==g]) for g in chosen])
    frames,a,_,_,eps,idx,state=read(task,episode_selector=select,episode_limit=1024)
    assert len(set(group(task,eps)))==len(eps) and set(group(task,eps)).isdisjoint(excluded)
    assert set(eps).isdisjoint(old)
    torch.set_num_threads(1)
    model=model_for(task,a.shape[-1])
    encoded=[]
    with torch.inference_mode():
        for part in np.array_split(frames,5):
            x=torch.from_numpy(part).permute(0,1,4,2,3).float()/255
            x=(x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
            encoded.append(model.encode({"pixels":x})["emb"].numpy())
    z=np.concatenate(encoded)
    with np.load(ROOT/"prospective"/task/"observations.npz") as ref:
        mu,sd=ref["mean"],ref["sd"]
    np.savez_compressed(p/"test.npz",eps=eps,idx=idx,start=z[:,0],goal=z[:,-1],actions=a,mean=mu,sd=sd,**state)


def freeze(task):
    folder=FOLDER/task
    assert not list(folder.glob("*/prediction-sha256.txt"))
    sample(task)
    make_pairs(task,FOLDER,860717+TASKS.index(task),593681)
    _,pack,rows,actions=cases(task,FOLDER)
    ix=[r["q"] for r in rows]
    scores=score_actions(task,actions,pack["start"][ix],pack["goal"][ix],pack["mean"],pack["sd"],rows) if ix else []
    for j,arm in enumerate(ARMS):
        p=folder/arm
        side=[dict(q=r["q"],episode=r["episode"],**{k:(j-.5)*r[k] for k in ("zero","mean","neighbors","fixed")}) for r in scores]
        content=json.dumps(side,indent=2,allow_nan=False).encode()
        (p/"scores.json").write_bytes(content)
        (p/"frozen-sha256.txt").write_text(hashlib.sha256(content).hexdigest())
        (p/"inputs-sha256.txt").write_text(hashlib.sha256((p/"observations.npz").read_bytes()).hexdigest())
    print(task,len(ix),"frozen pairs",flush=True)


if __name__=="__main__":
    mode,task=sys.argv[1:3]
    if mode=="prepare":
        freeze(task)
    elif mode=="evaluate":
        seed=int(sys.argv[3])
        assert seed in SEEDS
        for arm in ARMS:
            p=FOLDER/task/arm
            assert (p/"inputs-sha256.txt").read_text()==hashlib.sha256((p/"observations.npz").read_bytes()).hexdigest()
        planning.OUT,planning.ARMS=FOLDER,ARMS
        planning.evaluate(task,seed)
