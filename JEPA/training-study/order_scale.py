"""Estimate a single order-response gain from factual trajectories using the unexecuted reversed forecast."""
import json
import sys
import numpy as np
import torch
from torch import nn
from method_pilot import HERE,ROOT,panel
from useful_residual import systems,panels_for
from order_teacher import coefficients
from order_train import PairFit,order_scores
from motion_train import measure


class Rescaled(nn.Module):
    def __init__(self,base,gain):
        super().__init__()
        self.base,self.gain=base,gain
        self.action_encoder=nn.Identity()

    def predict(self,h,u):
        b=self.base
        def f(z,a):
            return b.predict(z,b.action_encoder(a))
        raw=f(h,u)
        if self.gain==1 or h.shape[1]==1:
            return raw
        seq=[raw[:,:1]]
        for j in range(1,h.shape[1]):
            prefix=h[:,:j]
            old=u[:,:j-1]
            a,b0=u[:,j-1:j],u[:,j:j+1]
            ab=torch.cat([old,a,b0],1)
            ba=torch.cat([old,b0,a],1)
            def pair(cmd):
                mid=f(prefix,cmd[:,:-1])[:,-1:]
                return f(torch.cat([prefix,mid],1),cmd)[:,-1:]
            delta=(pair(ab)-pair(ba))/2
            seq.append(raw[:,j:j+1]+(self.gain-1)*delta)
        return torch.cat(seq,1)


@torch.no_grad()
def run(task):
    x,_,ids,m=systems(task)
    parts=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    u=torch.cat([p[1] for p in parts]).unfold(1,3,1).transpose(2,3).flatten(0,1)
    def terminal(raw):
        outs=[]
        for h,c in zip(x.split(48),raw.split(48)):
            ae=m.action_encoder(c)
            mid=m.predict(h[:,:2],ae[:,:2])[:,-1:]
            outs.append(m.predict(torch.cat([h[:,:2],mid],1),ae)[:,-1])
        return torch.cat(outs).double()
    ab,ba=terminal(u),terminal(u[:,[0,2,1]])
    d,y=(ab-ba)/2,x[:,3].double()-(ab+ba)/2
    flat=lambda q:(q[:,None]*3+np.arange(3)).flatten()
    d0,y0=torch.empty_like(d),torch.empty_like(y)
    for fold in np.array_split(np.random.default_rng(81643).permutation(len(ids)),4):
        tr,va=flat(np.setdiff1d(np.arange(len(ids)),fold)),flat(fold)
        h,a,b=x[:,1],u[:,1],u[:,2]
        pair=PairFit(h[tr],a[tr],b[tr])
        gram=pair.kernels(h[tr],a[tr],b[tr])[0]
        weights=torch.linalg.solve(gram+.1*gram.diagonal().mean()*torch.eye(len(tr),dtype=gram.dtype),
                                   torch.cat([d[tr],y[tr]],1))
        q=pair.kernels(h[va],a[va],b[va])[0]@weights
        d0[va],y0[va]=q.chunk(2,1)
    gains={"native":1.,"simple":max(0.,coefficients(d,y)),
           "adjusted":max(0.,coefficients(d-d0,y-y0))}
    panels=panels_for(task)
    held=panel(task,HERE/f"fresh-{task}.npz")
    out={"train":ids.tolist(),"ids":{k:d["ids"].tolist() for k,d in panels.items()},"gains":gains,"arms":{}}
    for k,g in gains.items():
        model=Rescaled(m,g).eval()
        row={"order":{},"general":measure(model,panels["primary"],held,task)}
        for tag,src in panels.items():
            probe=order_scores(m,model,k,src,tag,task)
            row["order"][tag]=probe["scores"]
            if k!="native":
                with open(HERE/f"order-gain-{task}.json","rb") as f:
                    original=json.load(f)["test"][tag]
                data=original["sources"]["imagined"]
                expected=g*g*np.array(data["pred_energy"])-2*g*np.array(data["dot"])+np.array(original["energy"])
                np.testing.assert_allclose(expected,probe["scores"]["end_only"]["order"],rtol=3e-4,atol=1e-4)
        out["arms"][k]=row
    (HERE/f"order-scale-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
