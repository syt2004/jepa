"""Prospective, parameter-free path score in a third disjoint cohort."""
import hashlib
import json
import sys

import numpy as np
import torch

from data import read
from prospective import model_for, HERE


def path_score(path):
    length = (path[1:]-path[:-1]).norm(dim=1)
    remaining = (path[:-1]-path[-1]).norm(dim=1).sum()
    horizon=len(length)
    arc=length.sum()
    weighted=(length*torch.arange(1,horizon+1)).sum()
    score=remaining/(horizon*arc.clamp_min(1e-12))
    timing=weighted/(horizon*arc.clamp_min(1e-12))
    directness=remaining/weighted.clamp_min(1e-12)
    torch.testing.assert_close(score,timing*directness)
    return float(score),float(timing),float(directness),float(arc)


@torch.inference_mode()
def main(task,replicate=False):
    torch.set_num_threads(3)
    target=HERE/("replication" if replicate else "timing")/task
    target.mkdir(parents=True,exist_ok=True)
    if (target/"scores.json").exists():
        raise FileExistsError(target/"scores.json")
    frames,actions,_,_,eps,indices,states=read(task,prospective="placement_holdout" if replicate else "timing")
    previous_sets=[HERE/task,HERE/"prospective"/task]
    if replicate: previous_sets.append(HERE/"timing"/task)
    for previous in previous_sets:
        with np.load(previous/"observations.npz") as old:
            assert not set(old["eps"]).intersection(eps)
            if task=="pusht":
                assert not {tuple(v) for v in old["state"][-len(old["eps"]):]}.intersection(tuple(v) for v in states["state"][-len(eps):])
    if task=="pusht":
        assert len({tuple(v) for v in states["state"][-len(eps):]})==len(eps)
    stats=json.loads((HERE/task/"scale.json").read_text())
    mean,sd=np.array(stats["mean"]),np.array(stats["sd"])
    model=model_for(task,actions.shape[-1])
    codes=[]
    for group in np.array_split(frames,12):
        x=torch.from_numpy(group).permute(0,1,4,2,3).float()/255
        x=(x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
        codes.append(model.encode({"pixels":x})["emb"])
    z=torch.cat(codes)
    ac=model.action_encoder(torch.tensor((actions-mean)/sd,dtype=torch.float32).reshape(len(z),5,-1))
    free=z[:,:1]
    for k in range(5):
        sub=slice(max(0,k-2),k+1)
        free=torch.cat((free,model.predict(free[:,sub],ac[:,sub])[:,-1:]),dim=1)
    rows=[]
    for q,clip in enumerate(z):
        s,t,d,l=path_score(clip)
        hybrid=torch.cat((free[q,:-1],clip[-1:]))
        rows.append(dict(q=q,episode=int(eps[q]),index=int(indices[q]),score=s,
                         timing=t,directness=d,arc=l,reverse=path_score(clip.flip(0))[0],
                         goal_motion=float((clip[-1]-clip[0]).norm()),
                         total_error=float((free[q,-1]-clip[-1]).norm()),imagined=path_score(hybrid)[0]))
    np.savez_compressed(target/"observations.npz",start=z[:,0],goal=z[:,-1],anchors=z,
                        actions=actions,eps=eps,mean=mean,sd=sd,**states)
    content=json.dumps(rows,indent=2).encode()
    (target/"scores.json").write_bytes(content)
    print(task,len(rows),hashlib.sha256(content).hexdigest(),flush=True)


if __name__=="__main__":
    main(sys.argv[1],"--replicate" in sys.argv)
