"""Score the two sealed seed schedules without using simulator outcomes for selection."""
import hashlib
import json
from pathlib import Path

import numpy as np

from conditional_support import describe

ROOT = Path(__file__).resolve().parent/"support-holdout"
TASKS = ("tworooms","reacher","pusht","cube")
SEEDS = (651701,976481)


def collect():
    rows = []
    counts = {}
    for task in TASKS:
        folder = ROOT/task
        initial = json.loads((folder/"initial.json").read_bytes())
        selected = [r["q"] for r in initial if "fraction" in r]
        counts[task] = dict(attempts=len(initial),original_failed=sum(r.get("original_failed",False) for r in initial),
                            paired=len(selected))
        arms = ("original","alternative")
        sealed = {}
        for arm in arms:
            dest = folder/arm
            contents = (dest/"scores.json").read_bytes()
            assert hashlib.sha256(contents).hexdigest()==(dest/"frozen-sha256.txt").read_text()
            if selected:
                assert (dest/"prediction-sha256.txt").read_text()==hashlib.sha256(contents).hexdigest()
            sealed[arm] = json.loads(contents)
            assert [r["q"] for r in sealed[arm]]==selected
        outcomes = [json.loads((folder/f"physical-{seed}.json").read_bytes()) for seed in SEEDS]
        for j,q in enumerate(selected):
            fail = []
            for table in outcomes:
                values = []
                for arm in arms:
                    record = table[arm][j]
                    assert record["q"]==q and record["episode"]==initial[q]["episode"]
                    assert all(record[k]==v for k,v in sealed[arm][j].items())
                    values.append(int(record["failed"]))
                fail.append(values)
            rows.append(dict(task=task,q=q,episode=initial[q]["episode"],fail=fail,
                             support=[sealed[a][j]["support"] for a in arms]))
    return rows,counts


def summarize(rows, counts):
    tasks = np.array([r["task"] for r in rows])
    y = np.array([r["fail"] for r in rows])
    assert y.shape==(len(rows),2,2)
    x = np.array([r["support"] for r in rows])
    dx = x[:,0]-x[:,1]
    vote = np.where(abs(dx)>1e-12,np.sign(dx),0)
    d = y[:,:,1]-y[:,:,0]
    boost = vote*d.mean(1)[:,None]/2
    rng = np.random.default_rng(670819)
    w = np.ones((8001,len(rows)))
    for task in TASKS:
        mask = tasks==task
        n = int(mask.sum())
        if n:
            w[1:,mask] = rng.multinomial(n,np.full(n,1/n),size=8000)
    result = {}
    for key in ("all",*TASKS):
        use = (tasks==key) if key!="all" else np.ones(len(rows),bool)
        if not np.any(use):
            result[key] = dict(n=0)
            continue
        v = w[:,use]
        v = v/v.sum(1,keepdims=True)
        random = v@(1-y[use].mean((1,2)))
        original = v@(1-y[use,:,0].mean(1))
        gains = v@boost[use]
        seed_gain = (vote[use,0,None]*d[use]/2).mean(0)
        correct = ((abs(d[use])+vote[use,0,None]*d[use])/2).sum(0)
        selected = np.where(vote[use,0,None]>0,y[use,:,0],
                            np.where(vote[use,0,None]<0,y[use,:,1],y[use].mean(2)))
        assert np.allclose(1-selected.mean(),(random+gains[:,0])[0])
        assert np.allclose(seed_gain.mean(),gains[0,0])
        result[key] = dict(n=int(use.sum()),discordant=(d[use]!=0).sum(0).tolist(),
                           correct=correct.tolist(),random_success=random[0],always_a_success=original[0],
                           conditional_success=(random+gains[:,0])[0],conditional_gain=describe(gains[:,0]),
                           vs_original=describe(random+gains[:,0]-original),vs_global=describe(gains[:,0]-gains[:,2]),
                           vs_local=describe(gains[:,0]-gains[:,1]),seed_gain=seed_gain.tolist(),
                           choose_original=int((vote[use,0]>0).sum()))
    return dict(counts=counts,results=result)


def replication_difference(held):
    prior = json.loads((ROOT.parent/"paired-training"/"support-scores.json").read_bytes())
    prior = [r for r in prior if r["family"]=="transfer"]
    rng = np.random.default_rng(614085)
    per_task = []
    for task in TASKS:
        datasets = [[r for r in src if r["task"]==task] for src in (prior,held)]
        group = lambda r: r["episode"]//101 if task=="pusht" else r["episode"]
        assert {group(r) for r in datasets[0]}.isdisjoint(group(r) for r in datasets[1])
        samples = []
        for batch in datasets:
            votes = np.sign([r["support"][0][0]-r["support"][1][0] for r in batch])
            deltas = np.array([np.mean([b-a for a,b in r["fail"]]) for r in batch])
            gains = votes*deltas/2
            ids,code = np.unique([group(r) for r in batch],return_inverse=True)
            w = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=8000)[:,code]
            samples.append(np.r_[gains.mean(),(w@gains)/w.sum(1)])
        per_task.append(samples)
    old,new = np.mean(per_task,axis=0)
    return dict(old_macro=describe(old),new_macro=describe(new),new_minus_old_macro=describe(new-old))


if __name__=="__main__":
    rows,counts = collect()
    summary = summarize(rows,counts)
    summary["equal_task_replication"] = replication_difference(rows)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary["results"]["all"],indent=2))
