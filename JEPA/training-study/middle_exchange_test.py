"""Intervene on intermediate states in four deployed model checkpoints."""
import json
import sys

import numpy as np
import torch

from method_pilot import HERE, model_for
from protected_response import physical, predict
from witness_switch import pair_metrics


@torch.no_grad()
def run(task):
    ids,pre,prefix,branches,mid,follow,goal,dist=physical(task,set())
    n,k,d=mid.shape
    model=model_for(task,branches.shape[-1]//5).eval()
    past=pre.repeat_interleave(k,0)
    first=torch.cat((prefix.repeat_interleave(k,0),branches.reshape(n*k,1,-1)),1)
    second=torch.cat((first[:,1:],follow.repeat_interleave(k,0)),1)
    p=predict(model,past,first).reshape_as(mid)

    def read(v):
        history=torch.cat((past[:,1:],v.reshape(n*k,1,d)),1)
        return predict(model,history,second).reshape_as(goal)

    def score(pred):
        cost=(pred.double()[:,:,None]-goal.double()[:,None]).square().mean(-1)
        return pair_metrics(cost.numpy(),dist)

    def energy(v):
        return v.double().square().mean((1,2)).numpy()

    real=read(mid)
    predicted=read(p)
    out=dict(ids=ids,real=score(real),predicted=score(predicted),offsets=[])
    for shift in range(1,k):
        cross=read(mid.roll(shift,1))
        pred_cross=read(p.roll(shift,1))
        truth=real-cross
        estimate=predicted-pred_cross
        out['offsets'].append(dict(real_swap=score(cross),predicted_swap=score(pred_cross),
            reader_effect=energy(truth).tolist(),residual=energy(truth-estimate).tolist(),
            wrong_residual=energy(truth-estimate.roll(1,0)).tolist()))
    (HERE/f'middle-exchange-test-{task}.json').write_text(json.dumps(out,allow_nan=False))
    print(task,n,k,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for task in sys.argv[1:]:
        run(task)
