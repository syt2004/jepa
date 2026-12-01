"""Freeze the unchanged demonstration score on fresh physical goal-reaching pairs."""
import hashlib
import json
import sys

import numpy as np
import torch

import plan_probability as planning
from conditional_support import ROOT, scale, support_for, views
from data import read
from prospective import model_for


DEST = ROOT/"support-holdout"
TASKS = ("tworooms","reacher","pusht","cube")
SEEDS = (651701,976481)


def group(task, eps):
    return eps//101 if task=="pusht" else eps


def old_paths(task):
    return [ROOT/task,*[ROOT/s/task for s in ("prospective","timing","replication","factual-support","task-units")]]


def prepare(task):
    folder = DEST/task
    folder.mkdir(exist_ok=True)
    if (folder/"test.npz").exists():
        return
    previous = []
    for path in old_paths(task):
        with np.load(path/"observations.npz") as d:
            previous.extend(d["eps"].tolist())
    with np.load(ROOT/"probability"/task/"test.npz") as d:
        previous.extend(d["eps"].tolist())
    old_pairs = json.loads((ROOT/"paired-training"/"inputs.json").read_bytes())
    forbidden = {r["group"] for r in old_pairs if r["task"]==task}
    for path in old_paths(task)[:2]:
        with np.load(path/"observations.npz") as d:
            forbidden.update(group(task,d["eps"]).tolist())
    def select(lengths):
        ids = np.flatnonzero(lengths>=26)
        ids = ids[~np.isin(ids,previous) & ~np.isin(group(task,ids),list(forbidden))]
        rng = np.random.default_rng(810229)
        groups = group(task,ids)
        chosen = rng.choice(np.unique(groups),20,replace=False)
        return np.array([rng.choice(ids[groups==g]) for g in chosen])
    frames, actions, _, _, eps, idx, states = read(task,episode_selector=select)
    assert len(set(eps))==20 and set(eps).isdisjoint(previous)
    assert set(group(task,eps)).isdisjoint(forbidden)
    torch.set_num_threads(1)
    model = model_for(task,actions.shape[-1])
    codes = []
    with torch.inference_mode():
        for part in np.array_split(frames,5):
            x = torch.from_numpy(part).permute(0,1,4,2,3).float()/255
            x = (x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
            codes.append(model.encode({"pixels":x})["emb"].numpy())
    z = np.concatenate(codes)
    with np.load(ROOT/"prospective"/task/"observations.npz") as d:
        mean,sd = d["mean"],d["sd"]
    np.savez_compressed(folder/"test.npz",start=z[:,0],goal=z[:,-1],actions=actions,eps=eps,idx=idx,
                        mean=mean,sd=sd,**states)
    print(task,"20 fresh episodes encoded",flush=True)


def freeze(task):
    folder = DEST/task
    if list(folder.glob("*/prediction-sha256.txt")):
        raise RuntimeError("Search already started")
    with np.load(folder/"test.npz") as d:
        pack = dict(d)
    old = json.loads((ROOT/"paired-training"/"inputs.json").read_bytes())
    excluded = {r["group"] for r in old if r["task"]==task}
    refs = [views(p,pack["mean"],pack["sd"]) for p in old_paths(task)[:2]]
    ids = np.concatenate([e for e,_ in refs])
    keep = ~np.isin(group(task,ids),list(excluded))
    assert set(group(task,ids[keep])).isdisjoint(group(task,pack["eps"]))
    bank = [np.concatenate([x[k] for _,x in refs])[keep] for k in range(3)]
    bandwidth = [scale(x) for x in bank]
    donors = []
    for cohort in planning.COHORTS:
        with np.load(ROOT/cohort/task/"observations.npz") as d:
            donors.extend(d["actions"][~np.isin(group(task,d["eps"]),group(task,pack["eps"]))])
    ix, alt, meta = planning.alternatives(task,pack,np.asarray(donors),skip_unsuccessful=True)
    (folder/"initial.json").write_text(json.dumps(meta,indent=2))
    for arm,actions in (("original",pack["actions"][ix]),("alternative",alt)):
        dest = folder/arm
        dest.mkdir(exist_ok=True)
        rows = []
        if len(ix):
            x = [pack["start"][ix],pack["goal"][ix],((actions-pack["mean"])/pack["sd"]).reshape(len(ix),-1)]
            scores = support_for(x,bank,bandwidth)
            rows = [dict(q=int(q),episode=int(pack["eps"][q]),support=s.tolist()) for q,s in zip(ix,scores,strict=True)]
        np.savez_compressed(dest/"observations.npz",start=pack["start"][ix],goal=pack["goal"][ix],
                            eps=pack["eps"][ix],actions=actions)
        content = json.dumps(rows,indent=2,allow_nan=False).encode()
        (dest/"scores.json").write_bytes(content)
        (dest/"frozen-sha256.txt").write_text(hashlib.sha256(content).hexdigest())
    print(task,len(ix),"pairs sealed",flush=True)


if __name__=="__main__":
    mode,task = sys.argv[1:3]
    if mode=="prepare":
        prepare(task)
    elif mode=="freeze":
        freeze(task)
    elif mode=="evaluate":
        planning.OUT = DEST
        planning.evaluate(task,int(sys.argv[3]))
