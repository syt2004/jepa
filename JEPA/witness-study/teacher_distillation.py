"""Separate supervision from within-query data coverage, and audit absolute risks on natural plans."""
import json

import numpy as np
import torch

from conditional_support import distance,scale
from log_dynamics import COHORTS,auc
from log_path_risk import predict
from path_order import FOLDS,WAITS,estimate,subsets,summarize
from physical_risk import BATCHES,OUT,ROOT,TASKS,features,load,model_for,trajectory


def compare(task):
    rows,x=features(task,(*BATCHES,*WAITS))
    records=load(OUT/f"teacher-{task}.json")
    audit={(r["batch"],r["q"]):r for r in load(OUT/f"teacher-audit-{task}.json")}
    matched={(r["batch"],r["q"]):r for r in records["rows"]}
    query=[u.reshape(2*len(rows),-1) for u in x[:3]]
    for name,hold in FOLDS.items():
        test=np.array([r["batch"] in hold for r in rows])
        excluded={r["group"] for r,t in zip(rows,test) if t}
        train=np.array([r["batch"] in BATCHES and r["batch"]!=name and r["group"] not in excluded for r in rows])
        kernel=np.exp(-sum(distance(v,v)/scale(v[train.repeat(2)]) for v in query)/3)
        targets=np.array([np.sign(audit[r["batch"],r["q"]]["score_diff"]).mean(0) for r,t in zip(rows,train) if t])
        # The teacher receives the old searched actions to form labels; test predictions see only nominal inputs.
        pred=estimate(kernel,targets,train,test)
        for i,values in zip(np.flatnonzero(test),pred):
            rows[i].update(paired=values[0],paired_absolute=values[1])
    with np.load(ROOT/"prospective"/task/"observations.npz") as z:
        mu,sd=z["mean"],z["sd"]
    model=model_for(task,len(mu))
    ref_columns,ys=[],[]
    for split in COHORTS:
        examples=[r for r in records["natural"] if r["batch"]==split]
        if not examples:
            continue
        with np.load(ROOT/split/task/"observations.npz") as z:
            mapping={e:i for i,e in enumerate(z["eps"])}
            ix=[mapping[r["episode"]] for r in examples]
            h=torch.from_numpy(z["start"][ix]).reshape(len(ix),1,-1)
            g=torch.from_numpy(z["goal"][ix]).reshape(len(ix),1,-1)
            u=torch.tensor((z["actions"][ix]-mu)/sd,dtype=torch.float32).reshape(len(ix),5,-1)
        ref_columns.append([v.reshape(len(ix),-1).numpy() for v in (h,g,trajectory(model,h,u)-g)])
        ys.extend(r["shift"] for r in examples)
    bank=[np.concatenate(a) for a in zip(*ref_columns)]
    full=predict(bank,np.array(ys),query).reshape(-1,2)
    blind=predict(bank[:2],np.array(ys),query[:2]).reshape(-1,2)
    for r,f,b in zip(rows,full,blind):
        assert abs(b[1]-b[0])<1e-8
        np.testing.assert_allclose(f[1]-f[0],matched[r["batch"],r["q"]]["shift"],atol=2e-7)
        r.update(natural=f[1]-f[0],original_full=f[0],original_blind=b[0])
    return rows


def original_risk(rows):
    res={}
    rng=np.random.default_rng(885041)
    for task in TASKS:
        part=[r for r in rows if r["task"]==task and r["batch"] in ("probability","support-holdout")]
        y=np.array([np.asarray(r["fail"])[:,0] for r in part])
        scores=np.array([[r["original_full"],r["original_blind"]] for r in part])
        def run(indices):
            a=y[indices].reshape(-1)
            x=np.repeat(scores[indices],2,axis=0)
            return [auc(a,x[:,j]) for j in range(2)]
        weights=[]
        for c in ("probability","support-holdout"):
            ix=np.array([i for i,r in enumerate(part) if r["batch"]==c])
            groups,inv=np.unique([part[i]["group"] for i in ix],return_inverse=True)
            assert len(groups)==len(ix)
            weights.append(rng.choice(ix,(1200,len(ix)),replace=True))
        ind=np.concatenate(weights,axis=1)
        point=run(np.arange(len(part)))
        values=np.array([run(i) for i in ind],dtype=float)
        res[task]=dict(n=len(y),failures=int(y.sum()),count=y.size,auc=point,valid=int(np.isfinite(values[:,0]).sum()))
        yield task,res[task],values


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[r for task in TASKS for r in compare(task)]
    result={k:summarize(v,("paired","paired_absolute","natural"),[("paired","natural"),("paired","fixed_A")])
            for k,v in subsets(rows)}
    estimates,draws={},[]
    for task,item,values in original_risk(rows):
        estimates[task]=item
        draws.append(values)
    macro=np.mean(draws,axis=0)
    point=np.array([v["auc"] for v in estimates.values()]).mean(0)
    estimates["macro"]=dict(auc=point.tolist(),difference=point[0]-point[1],
                            interval=np.nanquantile(macro[:,0]-macro[:,1],[.025,.975]).tolist(),
                            valid=int(np.isfinite(macro[:,0]).sum()))
    (OUT/"distillation.json").write_text(json.dumps(dict(paired=result,original_risk=estimates),indent=2,allow_nan=False))
    print(result["all"],estimates["macro"])
