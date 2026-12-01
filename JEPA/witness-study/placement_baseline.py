"""Read only reference actions and the goal when scoring the competing hypothesis."""
import json
import sys

import numpy as np
import torch

from prospective import HERE,model_for
from loss import forecast


@torch.inference_mode()
def main(task):
    folder=HERE/"replication"/task
    if (folder/"placement-results.json").exists():
        raise RuntimeError("Paired physical outcome already available")
    torch.set_num_threads(1)
    stat=json.loads((HERE/task/"scale.json").read_text())
    mean,sd=np.array(stat["mean"]),np.array(stat["sd"])
    model=model_for(task,len(mean))
    records={}
    for side in ("early","late"):
        with np.load(folder/("placement-"+side)/"observations.npz") as x:
            ids=x["eps"].tolist()
            if ids:
                a=torch.tensor((x["actions"]-mean)/sd,dtype=torch.float32).reshape(len(ids),5,-1)
                p=forecast(model,torch.from_numpy(x["start"])[:,None],a)
                values=(p-torch.from_numpy(x["goal"])).square().sum(-1).tolist()
                for ep,cost in zip(ids,values): records.setdefault(ep,{})[side]=cost
    (folder/"paired-cost-before-replay.json").write_text(json.dumps(records,indent=2))


if __name__=="__main__":
    main(sys.argv[1])
