"""Can the same 112 logged trajectories predict state-dependent action effects without deep optimization?"""
import json
import sys
import numpy as np
import torch
from torch import nn
from method_pilot import HERE,ROOT,panel
from motion_train import measure


class KernelMotion(nn.Module):
    def __init__(self,z,a,delta,mode,alpha):
        super().__init__()
        self.action_encoder=nn.Identity()
        self.z,self.a=z,a
        self.sz=torch.pdist(z).square().median().clamp_min(1e-12)
        self.sa=torch.pdist(a).square().median().clamp_min(1e-12)
        self.mode=mode
        gram=self.kernel(z,a)
        gram.diagonal().add_(alpha)
        self.mean=delta.mean(0)
        self.coef=torch.linalg.solve(gram,delta-self.mean)

    def kernel(self,x,u):
        state=torch.exp(-torch.cdist(x,self.z).square()/self.sz)
        act=torch.exp(-torch.cdist(u,self.a).square()/self.sa)
        return state+act+(state*act if self.mode=="interaction" else 0)

    def predict(self,h,a):
        x,u=h.flatten(0,1).double(),a.flatten(0,1).double()
        return h+(self.kernel(x,u)@self.coef+self.mean).to(h.dtype).reshape_as(h)


def run(task):
    parts=[panel(task,ROOT/s/task/"observations.npz") for s in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in parts]).double() for i in (0,1))
    ids=np.concatenate([p[2] for p in parts])
    test=panel(task,HERE/f"fresh-{task}.npz")
    assert not set(ids)&set(test[2])
    with np.load(HERE/f"choice-branches-{task}.npz") as f:
        b=dict(f)
    folds=np.random.default_rng(354780).permutation(len(ids))
    train,val=folds[24:],folds[:24]
    def make(ix,mode,alpha):
        x=z[ix,:-1].flatten(0,1)
        return KernelMotion(x,u[ix].flatten(0,1),(z[ix,1:]-z[ix,:-1]).flatten(0,1),mode,alpha)
    out={"ids":test[2].tolist(),"train":ids.tolist(),"tune":ids[val].tolist(),"arms":{}}
    for mode in ("additive","interaction"):
        losses={}
        for alpha in (.01,.1,1.,10.):
            m=make(train,mode,alpha)
            losses[alpha]=(m.predict(z[val,:-1],u[val])-z[val,1:]).square().mean().item()
        chosen=min(losses,key=losses.get)
        m=make(np.arange(len(ids)),mode,chosen)
        out["arms"][mode]={"ridge":chosen,"validation_mse":losses,"scores":measure(m,b,test,task)}
    (HERE/f"motion-kernel-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
