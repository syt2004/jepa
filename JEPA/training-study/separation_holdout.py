"""Stream additional evaluation clips, storing only six embeddings and logged actions per episode."""
import json
import sys
import os
import numpy as np
import torch
from innovation_audit import ROOT, HERE, TASKS, model_for
from data import read


@torch.inference_mode()
def build(task):
    dest=HERE/f"separation-holdout-{task}.npz"
    if dest.exists():
        with np.load(dest) as prior:
            assert len(prior["eps"])==48 and np.isfinite(prior["anchors"]).all()
        return
    rng = np.random.default_rng(618341)
    paths = [ROOT/s/task/"observations.npz" for s in ("","prospective","timing","replication","factual-support")]
    paths += [ROOT/"support-holdout"/task/"test.npz",HERE/f"fresh-{task}.npz"]
    with np.load(HERE/f"fresh-{task}.npz") as panel:
        old = panel["eps"].copy()
    used = set()
    for path in paths:
        with np.load(path) as data:
            used.update(data["eps"].tolist())
    def choose(lengths):
        if task=="pusht":
            # All demonstration groups have appeared in earlier studies. Only revisit held-out groups.
            chosen=[]
            for e in old:
                group = np.arange((e//101)*101, min((e//101+1)*101,len(lengths)))
                candidates=[v for v in group if v not in used and lengths[v]>=26]
                chosen.append(rng.choice(candidates))
            return np.array(chosen)
        valid = [i for i in range(len(lengths)) if i not in used and lengths[i]>=26]
        return rng.choice(valid,48,replace=False)
    pixels,actions,_,_,ids,idx,_ = read(task,episode_selector=choose,episode_limit=384,anchor_frames=True)
    assert len(set(ids)-used)==len(ids)==48
    model = model_for(task,actions.shape[-1])
    scale = json.loads((ROOT/task/"scale.json").read_text())
    result=[]
    for part in np.array_split(pixels,12):
        x=torch.from_numpy(part).permute(0,1,4,2,3).float()/255
        x=(x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
        result.append(model.encode({"pixels":x})["emb"].numpy())
    temp=HERE/f".separation-holdout-{task}-{os.getpid()}.npz"
    np.savez_compressed(temp,anchors=np.concatenate(result),
                        actions=actions,eps=ids,idx=idx,mean=scale["mean"],sd=scale["sd"])
    temp.replace(dest)
    print("additional evaluation clips",task,len(ids),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in sys.argv[1:] or TASKS:
        build(t)
