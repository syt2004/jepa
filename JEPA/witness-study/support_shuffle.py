"""Permute the context-to-demonstration action links, preserving query pairs and arm origins."""
import json
import sys

import numpy as np

from conditional_support import ROOT, distance, scale, views
from support_holdout_report import TASKS, collect


def votes(task, rows, archive):
    folder = ROOT/("probability" if archive else "support-holdout")/task
    with np.load(folder/"test.npz") as data:
        mean,sd = data["mean"],data["sd"]
    group = lambda ids: ids//101 if task=="pusht" else ids
    excluded = {r["group"] for r in json.loads((ROOT/"paired-training"/"inputs.json").read_bytes())
                if r["task"]==task}
    refs = [views(p,mean,sd) for p in (ROOT/task,ROOT/"prospective"/task)]
    keep = ~np.isin(group(np.concatenate([e for e,_ in refs])),list(excluded))
    bank = [np.concatenate([x[k] for _,x in refs])[keep] for k in range(3)]
    arms = []
    for name in ("original","alternative"):
        p = folder/name
        ids = {v["q"]:i for i,v in enumerate(json.loads((p/"scores.json").read_bytes()))}
        ix = [ids[r["q"]] for r in rows]
        arms.append([v[ix] for v in views(p,mean,sd)[1]])
    start,end,_ = arms[0]
    np.testing.assert_equal(start,arms[1][0])
    np.testing.assert_equal(end,arms[1][1])
    cond = distance(start,bank[0])/scale(bank[0])+distance(end,bank[1])/scale(bank[1])
    neighbors = np.argsort(cond,axis=1,kind="stable")[:,:8]
    kernel = np.exp(-np.stack([distance(x[2],bank[2]) for x in arms])/scale(bank[2]))
    kernel /= kernel.sum(2,keepdims=True)
    delta = kernel[0]-kernel[1]
    rng = np.random.default_rng(397401+TASKS.index(task))
    perm = np.stack([np.arange(len(bank[0])),*[rng.permutation(len(bank[0])) for _ in range(4000)]])
    vote = np.sign(delta[np.arange(len(rows))[None,:,None],perm[:,neighbors]].sum(2))
    x = np.array([r["support"] for r in rows])
    np.testing.assert_equal(vote[0],np.sign(x[:,0,0]-x[:,1,0]))
    return vote


if __name__=="__main__":
    archive = "archive" in sys.argv[1:]
    if archive:
        rows = [r for r in json.loads((ROOT/"paired-training"/"support-scores.json").read_bytes())
                if r["family"]=="transfer"]
    else:
        rows,_ = collect()
    gains = []
    for t in TASKS:
        query = [r for r in rows if r["task"]==t]
        y = np.array([r["fail"] for r in query])
        delta = (y[:,:,1]-y[:,:,0]).mean(1)/2
        gains.append(votes(t,query,archive)*delta)
    effects = np.concatenate(gains,axis=1).mean(1)
    result = dict(observed=effects[0],permuted_mean=effects[1:].mean(),
                  null_95=np.quantile(effects[1:],[.025,.975]).tolist(),
                  p_upper=float((1+np.count_nonzero(effects[1:]>=effects[0]-1e-12))/len(effects)),
                  permutations=len(effects)-1)
    dest = ROOT/("paired-training" if archive else "support-holdout")/"support-shuffle.json"
    dest.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)
