"""Separate the earlier command's direct token path from its effect through the middle image."""
import json
import sys
import numpy as np
import torch
from torch import nn
from useful_residual import systems,panels_for
from order_teacher import coefficients
from order_train import order_scores
from motion_train import measure
from method_pilot import HERE,panel


class PriorCommand(nn.Module):
    def __init__(self,base,gain):
        super().__init__()
        self.base,self.gain=base,gain
        self.action_encoder=nn.Identity()

    def predict(self,h,u):
        ae=self.base.action_encoder(u)
        pred=self.base.predict(h,ae)
        if h.shape[1]<2 or self.gain==1:
            return pred
        outputs=[pred[:,:1]]
        for j in range(1,h.shape[1]):
            other=ae[:,:j+1].clone()
            other[:,j-1]=other[:,j]
            alt=self.base.predict(h[:,:j+1],other)[:,-1:]
            true=pred[:,j:j+1]
            outputs.append(true+.5*(self.gain-1)*(true-alt))
        return torch.cat(outputs,1)


@torch.no_grad()
def run(task):
    x,a,ids,m=systems(task)
    calc=lambda h,ac:torch.cat([m.predict(v,w)[:,-1:] for v,w in zip(h.split(32),ac.split(32))])
    mid=calc(x[:,:2],a[:,:2])
    alt=a[:,[0,2,2]]
    out={"train":ids.tolist(),"fit":{},"panels":{},"general":{}}
    for key,center in (("observed",x[:,2:3]),("imagined",mid)):
        h=torch.cat([x[:,:2],center],1)
        p,q=calc(h,a)[:,0],calc(h,alt)[:,0]
        delta=(p-q)/2
        out["fit"][key]=coefficients(delta,x[:,3]-(p-delta))
    panels=panels_for(task)
    for tag,src in panels.items():
        with np.load(HERE/f"order-{tag}-{task}.npz") as f:
            cmds,y,real=[torch.from_numpy(f[k]) for k in ("actions","end","middle")]
            ids_=f["ids"].tolist()
        h=torch.from_numpy(src["pre"])[:,1:]
        old=torch.from_numpy(src["prefix"])[:,-1:]
        ends={}
        for j in (0,1):
            a,b=cmds[:,j:j+1],cmds[:,1-j:2-j]
            first=m.action_encoder(torch.cat([old,a],1))
            second=m.action_encoder(torch.cat([old,a,b],1))
            alt=m.action_encoder(torch.cat([old,b,b],1))
            predicted=calc(h,first)
            for key,center in (("observed",real[:,j:j+1]),("imagined",predicted)):
                z=torch.cat([h,center],1)
                p,q=calc(z,second)[:,0],calc(z,alt)[:,0]
                for role,g in (("native",1.),("neutral",0.),("fit",out["fit"][key]),("swapped",-1.)):
                    ends.setdefault(key+"_"+role,[]).append(p+.5*(g-1)*(p-q))
        scores={}
        for key,pair in ends.items():
            residual=torch.stack(pair,1).double()-y
            scores[key]={"mse":residual.square().mean((1,2)).tolist(),"order":(residual[:,0]-residual[:,1]).square().sum(1).tolist()}
        out["panels"][tag]={"ids":ids_,"scores":scores}
    held=panel(task,HERE/f"fresh-{task}.npz")
    for label,gain in (("native",1.),("neutral",0.),("fit",out["fit"]["imagined"])):
        adjusted=PriorCommand(m,gain).eval()
        out["general"][label]=measure(adjusted,panels["primary"],held,task)
    (HERE/f"order-memory-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
