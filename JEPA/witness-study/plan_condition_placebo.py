import json

import numpy as np
import torch

from plan_condition import BASE,DEST,TASK,bank,cases,infer,load


if __name__=="__main__":
    torch.set_num_threads(1)
    with (BASE/"transition.pt").open("rb") as f:
        net=torch.jit.load(f)
    prior=np.load(BASE/"prior.npz")["state"]
    _,pack,pairs,actions=cases(TASK,BASE)
    *_,decode=bank()
    poses,goals=[decode(pack[k]) for k in ("start","goal")]
    allrows={}
    for name,plans,rows in (("pairs",actions,pairs),
                          ("natural",pack["actions"][:,None],load(DEST/"natural"/"scores.json"))):
        output=[]
        for r,a in zip(rows,np.roll(plans,-1,axis=0),strict=True):
            q=r["q"]
            x,w=infer(net,prior,poses[q],goals[q],a)
            output.append(dict(q=q,episode=r["episode"],v=(w["both"]@x[:,2:]).tolist()))
        allrows[name]=output
    (DEST/"misassigned-actions.json").write_text(json.dumps(allrows,allow_nan=False))
