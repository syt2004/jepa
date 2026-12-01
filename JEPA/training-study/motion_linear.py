"""A small-data comparator using only the recorded action and corresponding observed displacement."""
import json
import sys

import numpy as np
import torch
from torch import nn

from method_pilot import HERE,ROOT,panel
from motion_train import measure


class LinearMotion(nn.Module):
    def __init__(self,coef,action_mean,change_mean):
        super().__init__()
        self.register_buffer("coef",coef.float())
        self.register_buffer("action_mean",action_mean.float())
        self.register_buffer("change_mean",change_mean.float())
        self.action_encoder=nn.Identity()

    def predict(self,h,a):
        return h+(a-self.action_mean)@self.coef+self.change_mean


def run(task):
    train=[panel(task,ROOT/p/task/"observations.npz") for p in ("prospective","timing","replication")]
    z,u=(torch.cat([p[i] for p in train]).double() for i in (0,1))
    train_ids=np.concatenate([p[2] for p in train])
    test=panel(task,HERE/f"fresh-{task}.npz")
    with np.load(HERE/f"choice-branches-{task}.npz") as f:
        branches=dict(f)
    assert not set(test[2])&set(train_ids) and branches["ids"].tolist()==test[2].tolist()
    delta=(z[:,1:]-z[:,:-1]).flatten(0,1)
    action=u.flatten(0,1)
    output={"train":train_ids.tolist(),"ids":test[2].tolist(),"arms":{}}
    scramble=torch.randperm(len(u),generator=torch.Generator().manual_seed(608099))
    for key,inputs in (("mean",action),("action",action),("wrong",u[scramble].flatten(0,1))):
        am,dm=inputs.mean(0),delta.mean(0)
        coef=torch.linalg.lstsq(inputs-am,delta-dm,driver="gelsd").solution
        if key=="mean":
            coef.zero_()
        net=LinearMotion(coef,am,dm)
        output["arms"][key]=measure(net,branches,test,task)
    (HERE/f"motion-linear-{task}.json").write_text(json.dumps(output,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
