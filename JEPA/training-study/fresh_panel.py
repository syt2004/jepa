"""Select verification episodes in original archives and store only embeddings and small state arrays."""
import json
import sys
import numpy as np
import torch
from innovation_audit import HERE,ROOT,TASKS,model_for
from data import read


@torch.inference_mode()
def build(task):
    exclude=set()
    for split in ("prospective","timing","replication"):
        with np.load(ROOT/split/task/"observations.npz") as p:
            exclude.update(p["eps"]//101 if task=="pusht" else p["eps"])
    def select(lengths):
        choices=np.flatnonzero(lengths>=26)
        if task=="pusht":
            choices=choices[choices%101==0]
        groups=choices//101 if task=="pusht" else choices
        available=choices[~np.isin(groups,list(exclude))]
        return np.random.default_rng(1149137).choice(available,size=48,replace=False)
    x,u,_,_,ep,index,states=read(task,episode_selector=select,episode_limit=384,anchor_frames=True)
    m=model_for(task,u.shape[-1])
    scale=json.loads((ROOT/task/"scale.json").read_text())
    emb=[]
    for batch in np.array_split(x,12):
        px=torch.from_numpy(batch).permute(0,1,4,2,3).float()/255
        px=(px-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
        emb.append(m.encode({"pixels":px})["emb"].numpy())
    z=np.concatenate(emb)
    np.savez_compressed(HERE/f"fresh-{task}.npz",anchors=z,actions=u,eps=ep,idx=index,
                        mean=scale["mean"],sd=scale["sd"],**states)
    print(task,len(ep),flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    for t in sys.argv[1:] or TASKS:
        build(t)
