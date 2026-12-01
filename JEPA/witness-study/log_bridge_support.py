"""Compare imagined path shape with real paths to similar offline goals."""
import json

import numpy as np
import torch

from conditional_support import distance,scale
from path_order import WAITS,subsets,summarize
from physical_risk import ROOT,OUT,BATCHES,TASKS,features,load


def bridge(path):
    alpha = np.arange(1,5,dtype=float)[None,:,None]/5
    return (path[:,1:5]-(1-alpha)*path[:,:1]-alpha*path[:,5:6]).reshape(len(path),-1)


def run(task):
    rows,values = features(task,(*BATCHES,*WAITS))
    excluded = {r["group"] for r in rows}
    ref = []
    for split in ("prospective","timing","replication"):
        with np.load(ROOT/split/task/"observations.npz") as z:
            groups = z["eps"]//101 if task=="pusht" else z["eps"]
            ref.extend(z["anchors"][~np.isin(groups,list(excluded))])
    ref = np.array(ref,dtype=float)
    h,g = [v.reshape(2*len(rows),-1).astype(float) for v in values[:2]]
    path = np.concatenate([h[:,None],values[2].reshape(len(h),5,-1)+g[:,None]],axis=1)
    qshape,bank = bridge(path),bridge(ref)
    bandwidth = scale(bank)
    log_kernel = -distance(qshape,bank)/bandwidth
    np.testing.assert_equal(h[::2],h[1::2])
    np.testing.assert_equal(g[::2],g[1::2])
    ctx = distance(h[::2],ref[:,0])/scale(ref[:,0]) + distance(g[::2],ref[:,-1])/scale(ref[:,-1])
    nearest = np.argsort(ctx,axis=1,kind="stable")[:,:8]
    # log(mean(exp(x))) is evaluated in log space so distant queries remain finite.
    local = -np.logaddexp.reduce(np.take_along_axis(log_kernel,nearest.repeat(2,axis=0),axis=1),axis=1)+np.log(8)
    global_ = -np.logaddexp.reduce(log_kernel,axis=1)+np.log(len(bank))
    scores = [v.reshape(len(rows),2) for v in (local,global_,(qshape*qshape).sum(1))]
    for i,r in enumerate(rows):
        for key,v in zip(("local","global","energy"),scores):
            r[key] = float(v[i,1]-v[i,0])
    rng = np.random.default_rng(561713+TASKS.index(task))
    perms = np.stack([np.arange(len(bank)),*[rng.permutation(len(bank)) for _ in range(4000)]])
    # One permutation per environment consistently reassigns real paths to contexts.
    permuted = perms[:,nearest]
    a,b = log_kernel[::2],log_kernel[1::2]
    ix = np.arange(len(rows))[None,:,None]
    vote = np.sign(np.logaddexp.reduce(a[ix,permuted],axis=2)-np.logaddexp.reduce(b[ix,permuted],axis=2))
    np.testing.assert_equal(vote[0],np.sign([r["local"] for r in rows]))
    diffs = [np.diff(r["fail"],axis=1).mean()/2 for r in rows]
    return rows,vote*np.array(diffs),len(bank)


if __name__=="__main__":
    torch.set_num_threads(1)
    all_rows,permutations,bank = [],[],{}
    for task in TASKS:
        rows,perms,bank[task]=run(task)
        all_rows.extend(rows)
        permutations.append(perms)
    perms = np.concatenate(permutations,axis=1)
    lookup = {(r["task"],r["batch"],r["q"]):i for i,r in enumerate(all_rows)}
    result = {}
    for k,part in subsets(all_rows):
        result[k]=summarize(part,("local","global","energy"),[("local",s) for s in ("fixed_A","global","energy")])
        inds = [lookup[r["task"],r["batch"],r["q"]] for r in part]
        gain = perms[:,inds].mean(1)
        np.testing.assert_allclose(gain[0],result[k]["local"]["point"],atol=1e-12)
        result[k]["permuted"] = dict(mean=gain[1:].mean(),null95=np.quantile(gain[1:],[.025,.975]).tolist(),
                                     p_upper=(1+np.sum(gain[1:]>=gain[0]-1e-12))/len(gain))
    for name,data in (("bridge-support-scores",all_rows),("bridge-support-results",dict(bank=bank,results=result))):
        (OUT/f"{name}.json").write_text(json.dumps(data,indent=2,allow_nan=False))
    print(json.dumps({k:v["local"] for k,v in result.items()},indent=2))
