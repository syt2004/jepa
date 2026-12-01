"""Track the effect of the warm start through CEM separately from its execution outcome."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from seed_report import TASKS

ROOT=Path(__file__).resolve().parent


def paired_actions(task,study,latent=False):
    folder=ROOT/study/task
    old=study=="factual-support"
    first,second=(("original","reversed") if old else ("original","alternative"))
    seeds=(910231,181964,742191) if old else (713413,824953)
    paths=[folder/first,folder/second]
    scores=[json.loads((p/"scores.json").read_bytes()) for p in paths]
    ids=[r["q"] for r in scores[1]]
    lookup={r["q"]:i for i,r in enumerate(scores[0])}
    selection=[np.array([lookup[q] for q in ids]),np.arange(len(ids))]
    with np.load(folder/("observations.npz" if old else "test.npz")) as inputs:
        mu,sd=inputs["mean"],inputs["sd"]
        starts=inputs["start"][ids].reshape(len(ids),1,-1)
        goals=inputs["goal"][ids].reshape(len(ids),-1)
    if latent:
        from prospective import model_for
        from loss import forecast
        import torch
        torch.set_num_threads(1)
        model=model_for(task,len(mu))
        history=torch.from_numpy(starts)
    arms=[]
    for side,(p,ix) in enumerate(zip(paths,selection,strict=True)):
        with np.load(p/"observations.npz") as inputs:
            a=inputs["actions"][ix]
            np.testing.assert_equal(inputs["eps"][ix],[r["episode"] for r in scores[1]])
        trajectories=[a]
        recorded_initial=None
        recorded_finals=[]
        for seed in seeds:
            if old and seed==181964 and side==0:
                arr=np.load(folder/"cem-actions.npy")[ids]
                logs=json.loads((folder/"cem.json").read_bytes())
                selected_logs=[logs[q] for q in ids]
            else:
                file="cem-actions.npy" if old and seed==910231 else f"seed-{seed}-actions.npy"
                arr=np.load(p/file)[ix]
                logs=json.loads((p/file.replace("-actions.npy",".json")).read_bytes())
                selected_logs=[logs[i] for i in ix]
            recorded_initial=np.array([r["start"] for r in selected_logs])
            recorded_finals.append(np.array([r["final"] for r in selected_logs]))
            trajectories.append(arr)
        if latent:
            predicted=[]
            with torch.inference_mode():
                for raw,cost in zip(trajectories,[recorded_initial,*recorded_finals],strict=True):
                    u=torch.tensor((raw-mu)/sd,dtype=torch.float32).reshape(len(ids),5,-1)
                    z=forecast(model,history,u).numpy()
                    np.testing.assert_allclose(((z-goals)**2).sum(1),cost,atol=5e-4,rtol=3e-5)
                    predicted.append(z)
                arms.append(np.stack(predicted,axis=1))
        else:
            arms.append((np.stack(trajectories,axis=1)-mu)/sd)
    arms=[a.reshape(len(ids),len(seeds)+1,-1).astype(float) for a in arms]
    delta=arms[1]-arms[0]
    off_diagonal=[(arms[1][:,j]-arms[0][:,i]) for i in range(1,1+len(seeds))
                  for j in range(1,1+len(seeds)) if i!=j]
    uncoupled=np.stack(off_diagonal,axis=1)
    return [dict(q=q,group=(r["episode"]//101 if task=="pusht" else r["episode"]),
                 delta=d,uncoupled=u) for q,r,d,u in zip(ids,scores[1],delta,uncoupled,strict=True)]


def vectors(rows):
    a=np.stack([r["delta"] for r in rows])
    initial=a[:,0]
    final=a[:,1:]
    base=np.mean(initial**2,axis=-1)
    assert np.all(base>1e-12)
    alignment=(final*initial[:,None,:]).mean(axis=-1)
    cross=np.mean([(final[:,i]*final[:,j]).mean(-1) for i,j in combinations(range(final.shape[1]),2)],axis=0)
    correct=((np.sign(alignment)+1)/2).mean(axis=1)
    all_correct=np.all(alignment>0,axis=1)
    uncoupled=np.stack([r["uncoupled"] for r in rows])
    off=(uncoupled*initial[:,None,:]).mean(-1)
    return np.column_stack([np.ones(len(a)),base,alignment.mean(axis=1),cross,correct,all_correct,
                            ((np.sign(off)+1)/2).mean(1)])


def summary(v):
    n,base,projection,cross,correct,always,off=np.moveaxis(v,-1,0)
    return np.stack([projection/base,cross/base,correct/n,always/n,off/n],axis=-1)


def analyze(study,latent):
    rng=np.random.default_rng(93171)
    tasks={}
    boot=np.zeros((10000,7))
    total=np.zeros(7)
    for task in TASKS:
        rows=paired_actions(task,study,latent)
        v=vectors(rows)
        point=v.sum(axis=0)
        total+=point
        tasks[task]=dict(n=len(rows),point=summary(point).tolist(),all_correct=int(point[5]))
        group=np.array([r["group"] for r in rows])
        groups=np.stack([v[group==k].sum(axis=0) for k in np.unique(group)])
        boot+=groups[rng.integers(len(groups),size=(len(boot),len(groups)))].sum(axis=1)
    return dict(tasks=tasks,point=summary(total).tolist(),ci=np.quantile(summary(boot),[.025,.975],axis=0).tolist())


if __name__=="__main__":
    import sys
    study=sys.argv[1]
    result={name:analyze(study,latent) for name,latent in [("actions",False),("latents",True)]}
    (ROOT/study/"search-memory.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result))
