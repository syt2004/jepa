"""Is temporal alignment necessary for pre-search selection? Hold labels and folds fixed."""
import itertools
import json

import numpy as np
import torch

from conditional_support import distance, scale
from physical_risk import BATCHES, OUT, TASKS, features, load, pair_kernel

WAITS = ("timing","replication")
FOLDS = {**{b:(b,) for b in BATCHES},"wait":WAITS}


def set_kernel(path, bandwidth):
    """Gaussian kernel averaged over the relative permutation group, with unit diagonal."""
    n, steps, width = path.shape
    frames = path.reshape(n*steps,width)
    d = distance(frames,frames).reshape(n,steps,n,steps).transpose(1,3,0,2)
    out = np.zeros((n,n))
    index = np.arange(steps)
    permutations = list(itertools.permutations(range(steps)))
    for perm in permutations:
        out += np.exp(-d[index,perm].sum(0)/bandwidth)
    out /= len(permutations)
    norm = np.sqrt(out.diagonal().copy())
    return out/(norm[:,None]*norm[None,:])


def estimate(matrix, y, train, test):
    k = pair_kernel(matrix)[:,train]
    k /= np.diag(k[train]).mean()
    return k[test]@np.linalg.solve(k[train]+np.eye(train.sum()),y)


def apply(rows,x):
    n = len(rows)
    path = x[2].reshape(2*n,5,-1).astype(float)
    flat = path.reshape(2*n,-1)
    hh,gg = [v.reshape(2*n,-1) for v in x[:2]]
    blocks = {"ordered":flat,"mean":path.mean(1),**{f"step{t+1}":path[:,t] for t in range(5)}}
    dist = {k:distance(v,v) for k,v in blocks.items()}
    for name,hold in FOLDS.items():
        test = np.array([r["batch"] in hold for r in rows])
        excluded = {r["group"] for r,t in zip(rows,test) if t}
        train = np.array([r["batch"] in BATCHES and r["batch"]!=name and r["group"] not in excluded for r in rows])
        arm_train = train.repeat(2)
        y = np.array([np.diff(r["error"],axis=1).mean() for r,t in zip(rows,train) if t])
        visual = np.exp(-(distance(hh,hh)/scale(hh[arm_train])+distance(gg,gg)/scale(gg[arm_train]))/3)
        kernels = {k:np.exp(-dist[k]/(3*scale(v[arm_train]))) for k,v in blocks.items()}
        bandwidth = 3*scale(flat[arm_train])
        kernels["set"] = set_kernel(path,bandwidth)
        # Reordering individual paths must leave every unordered comparison invariant.
        check = path[:5].copy()
        for j in range(len(check)):
            check[j] = np.roll(check[j],j,axis=0)
        np.testing.assert_allclose(kernels["set"][:5,:5],set_kernel(check,bandwidth),atol=1e-10)
        for k,v in kernels.items():
            pred = estimate(visual*v,y,train,test)
            for j,i in enumerate(np.flatnonzero(test)):
                rows[i][k] = float(pred[j])


def summarize(rows,methods,contrasts):
    weights = np.ones((8001,len(rows)))
    rng = np.random.default_rng(384921)
    for batch in sorted({r["batch"] for r in rows}):
        for task in TASKS:
            ix = [i for i,r in enumerate(rows) if (r["batch"],r["task"])==(batch,task)]
            if ix:
                groups,code=np.unique([rows[i]["group"] for i in ix],return_inverse=True)
                weights[1:,ix]=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=8000)[:,code]
    weights /= weights.sum(1,keepdims=True)
    differences = np.array([np.diff(r["fail"],axis=1).mean()/2 for r in rows])
    effect = {k:np.sign([r[k] for r in rows])*differences for k in methods}
    effect["fixed_A"] = differences
    for a,b in contrasts:
        effect[a+"_minus_"+b] = effect[a]-effect[b]
    result = {"n":len(rows)}
    for k,v in effect.items():
        draws = weights@v
        result[k] = dict(point=draws[0],ci=np.quantile(draws[1:],[.025,.975]).tolist())
    return result


def subsets(rows):
    yield "all",rows
    for name,keys in {**FOLDS,"earlier":BATCHES}.items():
        yield name,[r for r in rows if r["batch"] in keys]


if __name__=="__main__":
    torch.set_num_threads(1)
    reference = {(r["task"],r["batch"],r["q"]):r for r in load(OUT/"transfer-scores.json")}
    master = []
    for task in TASKS:
        rows,x = features(task,(*BATCHES,*WAITS))
        apply(rows,x)
        for r in rows:
            prev = reference[task,r["batch"],r["q"]]
            np.testing.assert_allclose([r["ordered"],r["step5"]],
                                       [prev["trajectory_continuous"],prev["terminal_continuous"]],atol=1e-7)
        master.extend(rows)
    methods = ["ordered","set","mean",*[f"step{t}" for t in range(1,6)]]
    comparisons = [("ordered",k) for k in ("set","mean","step1","step5","fixed_A")]
    result = {k:summarize(v,methods,comparisons) for k,v in subsets(master)}
    for name,obj in (("order-scores",master),("order-results",result)):
        (OUT/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False))
    print(json.dumps(result["all"]))
