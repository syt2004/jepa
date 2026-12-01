"""Ground the latent command correction in held-out physical action choices."""
import json
import sys

import torch

from episodic_displacement import probe
from implicit_command import labels, terminal
from method_pilot import HERE, model_for, panel
from trace_offset import test_sets


@torch.no_grad()
def run(task):
    train_ids = set()
    from method_pilot import ROOT
    for folder in ("prospective","timing","replication"):
        _,_,ids=panel(task,ROOT/folder/task/"observations.npz")
        train_ids.update(ids)
    tests=test_sets(task,train_ids)
    out={}
    for tag,(ids,h,u,acts,end,dist) in tests.items():
        n,k=acts.shape[:2]
        m=model_for(task,u.shape[-1]//5).eval().requires_grad_(False)
        mid=m.predict(h[:,:2],m.action_encoder(u))[:,-1:]
        imag=torch.cat([h[:,:2],mid],1).repeat_interleave(k,0)
        a=torch.cat([u[:,None].expand(n,k,2,-1),acts[:,:,None]],2).flatten(0,1)
        logical,_,clean=labels(m,imag,a,h[:,2].repeat_interleave(k,0),end.flatten(0,1))
        joint=logical.reshape(n,k,-1)
        donor=torch.nn.functional.normalize(joint.roll(1,0),dim=-1)*joint.norm(dim=-1,keepdim=True)
        row={}
        for key,v in (("native",torch.zeros_like(logical)),("implied",logical),
                      ("shuffled",donor.flatten(0,1)),("opposite",-logical),("image",None)):
            if v is None:
                p=clean
            else:
                raw=a.clone()
                raw[:,-1]+=v.repeat(1,5)
                p=terminal(m,imag,m.action_encoder(raw))
            row[key]=probe(p.reshape_as(end),end,dist)
            row[key]["endpoint_mse"]=(p.reshape_as(end)-end).square().mean((1,2)).tolist()
        out[tag]={"ids":ids,"arms":row}
    (HERE/f"implicit-intervention-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:]:
        run(task)
