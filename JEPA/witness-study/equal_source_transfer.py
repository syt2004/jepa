"""Apply the previously published-in-workspace score to the new construction."""
import json
import sys

import numpy as np
import torch

from equal_source import ARMS,DEST,encode,load,model_for
from unscreened_distillation import run


def transfer(task):
    torch.set_num_threads(1)
    p=DEST/task
    meta=[r for r in load(p/"initial.json") if "fraction" in r]
    with np.load(p/"test.npz") as z:
        mu,sd=z["mean"],z["sd"]
    model=model_for(task,len(mu))
    views=[]
    for arm in ARMS:
        with np.load(p/arm/"observations.npz") as z:
            np.testing.assert_equal(z["eps"],[r["episode"] for r in meta])
            views.append(encode(model,z["start"],z["goal"],z["actions"],mu,sd))
    query=[np.stack(v,axis=1) for v in zip(*views,strict=True)]
    pred,count=run(task,additional_query=query)
    records=[dict(q=r["q"],episode=r["episode"],difference=float(d)) for r,d in zip(meta,pred[:,0],strict=True)]
    (p/"previous-rule.json").write_text(json.dumps(dict(historical=count,rows=records),indent=2,allow_nan=False))
    print(task,"historical scores reproduced",count,"new scores",len(records),flush=True)


if __name__=="__main__":
    transfer(sys.argv[1])
