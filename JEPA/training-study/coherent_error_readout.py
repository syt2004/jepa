"""Locate remaining physical choices that a separately supervised state reader can recover."""
import json
import sys

import numpy as np
import torch
from goal_log_odds import rollout
from method_pilot import HERE,ROOT,model_for,panel
from symmetric_order_ceiling import orders,cycle_edges
from target_bisector import cost
from task_units import readout,error_units
from trace_offset import test_sets


@torch.no_grad()
def run(task):
    sources=[ROOT/s/task for s in ("prospective","timing","replication")]
    train=set(np.concatenate([panel(task,path/"observations.npz")[2] for path in sources]).tolist())
    ids,h,pre,actions,obs,truth=test_sets(task,train)["natural"]
    model=model_for(task,actions.shape[-1]//5).eval().requires_grad_(False)
    p=rollout(model,h,pre,actions).double().numpy()
    y=obs.double().numpy()
    reader=readout(task,sources)
    def recover(x):
        return reader(x.reshape(-1,x.shape[-1])).reshape(*x.shape[:2],-1)
    ys=recover(y)
    pred,gold=orders(cost(p,y),truth)
    original,_=orders(cost(y,y),truth)
    mask=np.stack([~cycle_edges(g) for g in pred])&pred.astype(bool)
    bad=mask&gold.transpose(0,2,1).astype(bool)&original.astype(bool)
    good=mask&gold.astype(bool)&original.astype(bool)
    base=json.loads((HERE/f"symmetric-order-ceiling-{task}.json").read_bytes())
    np.testing.assert_equal(bad.sum((1,2)),base["outside_still_wrong_with_real_endpoints"])
    out={"train":sorted(train),"ids":ids,"persistent":int(bad.sum()),"consistently_right":int(good.sum()),"readers":{}}
    for kind,x in (("images",ys),("predictions",recover(p))):
        metric=error_units(task,x[:,:,None],ys[:,None],local=True)
        tested,_=orders(metric,truth)
        reversed_order=tested.transpose(0,2,1).astype(bool)
        fixed=(reversed_order&bad).sum((1,2))
        lost=(reversed_order&good).sum((1,2))
        ties=(~(reversed_order|tested.astype(bool))&(bad|good)).sum()
        stats=bad.sum((1,2))+good.sum((1,2))
        w=np.random.default_rng(4607).multinomial(len(ids),np.full(len(ids),1/len(ids)),5000)
        gap=100*(w@(fixed-lost))/(w@stats).clip(min=1)
        out["readers"][kind]={"fixed":int(fixed.sum()),"lost":int(lost.sum()),"ties":int(ties),
            "net_pp":float(100*(fixed-lost).sum()/stats.sum()),"ci":np.quantile(gap,[.025,.975]).tolist()}
    (HERE/f"coherent-error-readout-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,out["persistent"],out["consistently_right"],out["readers"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        run(name)
