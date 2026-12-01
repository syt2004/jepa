"""Read eight factual, equally long action plans per original PushT reset pose."""
import hashlib
import sys
import numpy as np
import torch
from method_pilot import HERE,ROOT,model_for
from choice_pixels import images
from data import read
from task_units import error_units


@torch.no_grad()
def extract():
    def select(lengths):
        assert len(lengths)%101==0
        selected=[]
        rng=np.random.default_rng(811401)
        for group in np.arange(len(lengths)).reshape(-1,101):
            eligible=group[lengths[group]>=26]
            if len(eligible)>=8:
                selected.append(rng.choice(eligible,8,replace=False))
        return np.concatenate(selected)
    pixels,a,_,_,ids,idx,states=read("pusht",episode_selector=select,from_reset=True)
    phys=states["state"][:2*len(ids)].reshape(-1,8,2,states["state"].shape[-1])
    true_start=states["state"][2*len(ids):]
    np.testing.assert_array_equal(phys[:,:,0].reshape(true_start.shape),true_start)
    np.testing.assert_equal(phys[:,:,0],np.broadcast_to(phys[:,:1,0],phys[:,:,0].shape))
    groups=(ids.reshape(-1,8)//101)
    assert (groups==groups[:,:1]).all() and len(set(groups[:,0]))==len(groups)
    with np.load(ROOT/"prospective/pusht/observations.npz") as obs:
        u=torch.tensor((a-obs["mean"])/obs["sd"],dtype=torch.float32).reshape(-1,5,10)
    m=model_for("pusht",2).eval()
    frames=torch.from_numpy(pixels)
    z=torch.cat([m.encode({"pixels":images(x)})["emb"] for x in frames.split(8)]).reshape(-1,8,2,192)
    hashes=np.array([hashlib.sha256(v[0].tobytes()).hexdigest() for v in pixels]).reshape(-1,8)
    goal=phys[:,:,1,:5]
    # Keep independent pose groups as the statistical unit.
    dist=error_units("pusht",goal[:,:,None],goal[:,None],local=True)
    np.savez_compressed(HERE/"logged-forks-pusht.npz",groups=groups[:,0],ids=ids.reshape(-1,8),
                        frames=idx.reshape(-1,8),start=z[:,:,0],end=z[:,:,1],actions=u.reshape(-1,8,5,10),
                        dist=dist,hashes=hashes)
    print("verified",len(groups),"reset poses",len(ids),"original plans",flush=True)


def raw_panel():
    # Reserve a second set of plans not used in the encoded equal-horizon pilot.
    with np.load(HERE/"logged-forks-pusht.npz") as primary:
        groups=primary["groups"]
        initial=primary["ids"]
    split=np.random.default_rng(2112701).permutation(len(groups))
    selected=np.r_[split[85:149],split[60:76],split[:32]]
    assert len(selected)==112 and len(set(selected))==112
    rng=np.random.default_rng(218019)
    def select(lengths):
        chosen=[]
        for i in selected:
            rows=groups[i]*101+np.arange(101)
            rows=np.setdiff1d(rows[lengths[rows]>=26],initial[i])
            chosen.append(rng.choice(rows,6,replace=False))
        return np.concatenate(chosen)
    frames,act,_,_,ids,idx,states=read("pusht",episode_selector=select,anchor_frames=True,from_reset=True)
    n=len(ids)
    state=states["state"][:2*n].reshape(-1,6,2,states["state"].shape[-1])
    np.testing.assert_array_equal(state[:,:,0],np.broadcast_to(state[:,:1,0],state[:,:,0].shape))
    assert not set(ids)&set(initial.flatten())
    with np.load(ROOT/"prospective/pusht/observations.npz") as f:
        u=((act-f["mean"])/f["sd"]).astype("float32").reshape(-1,6,5,10)
    goals=state[:,:,1,:5]
    dist=error_units("pusht",goals[:,:,None],goals[:,None],local=True)
    # Store the original pixels losslessly; no simulated actions or renders.
    np.savez_compressed(HERE/"logged-forks-raw-pusht.npz",groups=groups[selected],ids=ids.reshape(-1,6),
                        frames=frames.reshape(-1,6,*frames.shape[1:]),actions=u,dist=dist)
    print(len(groups[selected]),"poses,",n,"disjoint original plans",flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    raw_panel() if "--raw" in sys.argv else extract()
