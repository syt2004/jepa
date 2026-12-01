"""Test without post-search labels whether predictable factual path error transfers to planning risk."""
import json

import numpy as np
import torch

from conditional_support import distance, scale
from physical_risk import ROOT,OUT,TASKS,BATCHES,features,load,model_for,trajectory
from physical_risk_transfer import summarize


def kernel(a,b,band):
    return np.exp(-sum(distance(u,v)/s for u,v,s in zip(a,b,band,strict=True))/len(band))


def predict(train, target, test):
    bandwidth = [scale(x) for x in train]
    mean = target.mean(0)
    weights = np.linalg.solve(kernel(train,train,bandwidth)+np.eye(len(target)),target-mean)
    return mean + kernel(test,train,bandwidth)@weights


def run(task):
    rows,views = features(task,(*BATCHES,"timing","replication"))
    splits = ("prospective","timing","replication")
    excluded = {r["group"] for r in rows}
    group = lambda e: e//101 if task=="pusht" else e
    folders = [ROOT/s/task for s in splits]
    with np.load(folders[0]/"observations.npz") as z:
        mean,sd = z["mean"],z["sd"]
    model = model_for(task,len(mean))
    measurements,targets,groups = [],[],[]
    for folder in folders:
        with np.load(folder/"observations.npz") as z:
            group_ids = group(z["eps"])
            keep = ~np.isin(group_ids,list(excluded))
            if not keep.any():
                continue
            anchors = torch.from_numpy(z["anchors"][keep])
            torch.testing.assert_close(anchors[:,0],torch.from_numpy(z["start"][keep]))
            torch.testing.assert_close(anchors[:,-1],torch.from_numpy(z["goal"][keep]))
            u = torch.tensor((z["actions"][keep]-mean)/sd,dtype=torch.float32).reshape(len(anchors),5,-1)
        h,g = anchors[:,:1],anchors[:,-1:]
        path = trajectory(model,h,u)
        e = path-anchors[:,1:]
        raw = e[:,:4]
        bridge = raw-e[:,-1:]*torch.arange(1,5)[None,:,None]/5
        targets.append(np.stack([np.log1p((v.numpy()**2).sum(-1).mean(1)) for v in (bridge,raw)],axis=1))
        measurements.append([v.reshape(len(h),-1).numpy() for v in (h,g,path-g)])
        groups.extend(group_ids[keep])
    train = [np.concatenate(v) for v in zip(*measurements)]
    target = np.concatenate(targets)
    ids = np.array(groups)
    assert set(ids).isdisjoint(excluded)
    test = [v.reshape(2*len(rows),-1) for v in views[:3]]
    preds = predict(train,target,test).reshape(len(rows),2,2)
    for row,score in zip(rows,preds,strict=True):
        row.update(log_bridge=float(score[1,0]-score[0,0]),log_raw=float(score[1,1]-score[0,1]))
    # All training medians and means are recomputed excluding the entire validation group.
    baseline = np.empty_like(target)
    loo = np.empty_like(target)
    for gid in np.unique(ids):
        keep = ids!=gid
        loo[~keep] = predict([v[keep] for v in train],target[keep],[v[~keep] for v in train])
        baseline[~keep] = target[keep].mean(0)
    skill = 1-((loo-target)**2).sum(0)/((baseline-target)**2).sum(0)
    return rows,dict(log_episodes=len(target),log_groups=len(set(ids)),held_group_r2=skill.tolist())


if __name__=="__main__":
    torch.set_num_threads(1)
    comparisons = {(r["batch"],r["task"],r["q"]):r for r in load(OUT/"transfer-scores.json")}
    rows,calibration = [],{}
    for task in TASKS:
        scores,calibration[task] = run(task)
        for r in scores:
            ref = comparisons[r["batch"],task,r["q"]]
            assert r["episode"]==ref["episode"] and r["fail"]==ref["fail"]
            r.update({k:ref[k] for k in ("trajectory_continuous","terminal_continuous","direct_cost")})
        rows.extend(scores)
    result = {}
    for label,who in {**{s:(s,) for s in (*BATCHES,"timing","replication")},
                      "all":(*BATCHES,"timing","replication"),"wait":("timing","replication")}.items():
        batch = [r for r in rows if r["batch"] in who]
        result[label] = summarize(batch,("log_bridge","log_raw","trajectory_continuous","terminal_continuous","direct_cost"))
    for name,obj in (("log-scores",rows),("log-results",dict(results=result,calibration=calibration))):
        (OUT/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False))
    print(calibration)
    print({k:{m:v[m] for m in ("log_bridge","log_raw")} for k,v in result.items()})
