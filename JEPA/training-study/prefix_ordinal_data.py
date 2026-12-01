"""Collect original logged clips with synchronized images, control and diagnostic state."""
import sys

import numpy as np
import torch

from method_pilot import HERE,ROOT,model_for
from native_twelve_geometry import native_bank
from protected_pixels import images,resize
from data import read
from task_units import FIELD,native


@torch.no_grad()
def prepare(task):
    held,*_=native_bank(task)
    def select(length):
        rng=np.random.default_rng(52427)
        ids=np.arange(0,len(length),101 if task=="pusht" else 1)
        groups=ids//101 if task=="pusht" else ids
        allowed=ids[(length[ids]>=26)&~np.isin(groups,held)]
        return rng.choice(allowed,96,replace=False)
    px,act,_,_,ids,ix,fields=read(task,episode_selector=select,episode_limit=256,anchor_frames=True)
    groups=ids//101 if task=="pusht" else ids
    assert len(set(groups))==len(groups) and set(groups).isdisjoint(held)
    n=len(groups)
    state=native(task,fields[FIELD[task]][2*n:8*n]).reshape(n,6,-1)
    assert np.isfinite(state).all()
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        u=torch.from_numpy(((act-f["mean"])/f["sd"]).astype(np.float32).reshape(n,5,-1))
    raw=torch.from_numpy(px)
    model=model_for(task,act.shape[-1]).eval()
    frames=raw.reshape(-1,*raw.shape[-3:])
    emb=torch.cat([model.encode({"pixels":images(v[:,None])})["emb"][:,0] for v in frames.split(16)]).reshape(n,6,-1)
    np.savez_compressed(HERE/f"ordinal-input-{task}.tmp.npz",pixels=resize(raw).numpy(),z=emb.numpy(),u=u.numpy(),
                        state=state,ids=groups,raw_ids=ids,frame_index=ix)
    print(task,"96 original clips",flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    prepare(sys.argv[1])
