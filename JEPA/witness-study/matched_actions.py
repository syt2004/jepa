"""Construct equal-linear-response controls without reading any physical endpoint labels."""
import json
import hashlib
import sys

import numpy as np
import torch

from prospective import HERE, model_for, anchored
from loss import forecast


@torch.inference_mode()
def prepare(task):
    torch.set_num_threads(1)
    path = HERE/"prospective"/task
    dest = path/"matched.json"
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(path/"observations.npz") as x:
        anchors = torch.from_numpy(x["anchors"])
        control = torch.tensor((x["actions"]-x["mean"])/x["sd"],dtype=torch.float32).reshape(len(anchors),5,-1)
        dim = x["actions"].shape[-1]
        mean,sd=x["mean"],x["sd"]
    m = model_for(task,dim)
    plans,rows=[],[]
    for q,(images,a) in enumerate(zip(anchors,control)):
        n=a.numel()
        eye=torch.eye(n).reshape(n,*a.shape)
        pert=torch.cat((a+.02*eye,a-.02*eye))
        free=forecast(m,images[:1].expand(2*n,1,-1),pert)
        ref=anchored(m,images,pert,a[None])
        jf=(free[:n]-free[n:]).T.double()/.04
        jr=(ref[:n]-ref[n:]).T.double()/.04
        _,s,vh=torch.linalg.svd(jf,full_matrices=False)
        ridge=s.square().mean().clamp_min(1e-8)
        blind_energy=((jr@vh.T).square().sum(0)*ridge/(s.square()+ridge)).sum()
        weak=vh[n//2:]
        left,right=weak[::2].T,weak[1::2].T
        u,_,v=torch.linalg.svd((jr@left).T@(jr@right),full_matrices=False)
        first=left@u[:,0]
        second=right@v[0]
        plus=(first+second)/2**.5
        minus=(first-second)/2**.5
        torch.testing.assert_close((jf@plus).norm(),(jf@minus).norm(),rtol=1e-6,atol=1e-8)
        assert (jr@plus).norm()>=(jr@minus).norm()-1e-8
        move=.25*n**.5*torch.stack((plus,-plus,minus,-minus)).float().reshape(4,*a.shape)
        cand=a+move
        predicted=forecast(m,images[:1].expand(5,1,-1),torch.cat((a[None],cand)))
        measured=(predicted[1:]-predicted[0]).norm(dim=1).reshape(2,2).mean(1)
        rows.append(dict(q=q, weak_energy=float(blind_energy), free_high=float(measured[0]),free_low=float(measured[1]),
                         anchored_high=float((jr@plus).norm()),anchored_low=float((jr@minus).norm())))
        plans.append(cand.reshape(4,25,dim).numpy()*sd+mean)
    np.save(path/"matched-actions.npy",plans)
    content=json.dumps(rows,indent=2).encode()
    dest.write_bytes(content)
    (path/"matched-sha256.txt").write_text(hashlib.sha256(content).hexdigest())


if __name__=="__main__":
    prepare(sys.argv[1])
