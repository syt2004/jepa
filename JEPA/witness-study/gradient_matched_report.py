"""Summarize the realized-cost intervention and actual optimizer step sizes."""
from collections import Counter
import hashlib
import json

import numpy as np

from gradient_conflict import ARMS, DEST, PRIMARY, SEEDS, inputs, load
from physical_risk import TASKS


def actual_search(task):
    folder,pack,rows,actions=inputs(task,PRIMARY)
    delta=(np.load(DEST/task/"moves.npy")-actions)/pack["sd"]
    # Midpoint equals the scaled negative endpoint gradient by construction.
    descent=delta.mean(0).reshape(len(rows),2,-1)
    directions=[]
    for arm in ARMS:
        index={r["q"]:i for i,r in enumerate(load(folder/arm/"scores.json"))}
        idx=[index[r["q"]] for r in rows]
        directions.append([np.load(folder/arm/f"seed-{s}-actions.npy")[idx] for s in SEEDS])
    searched=np.transpose(directions,(1,2,0,3,4))
    moves=((searched-actions)/pack["sd"]).reshape(2,len(rows),2,-1)
    cosine=(moves*descent).sum(-1)/(np.linalg.norm(moves,axis=-1)*np.linalg.norm(descent,axis=-1))
    assert np.isfinite(cosine).all()
    return np.column_stack((np.sqrt((moves**2).mean(-1)).ravel(),cosine.ravel()))


def report():
    all_rows,actual=[],[]
    task_summary={}
    for task in TASKS:
        dest=DEST/task
        fp,meta=dest/"matched-moves.npy",dest/"matched-scores.json"
        assert hashlib.sha256(meta.read_bytes()+fp.read_bytes()).hexdigest()==(dest/"matched.sha256").read_text()
        replay=dest/"matched-replay.json"
        assert (dest/"matched.sha256").stat().st_mtime_ns<=replay.stat().st_mtime_ns
        start=len(all_rows)
        for p,r in zip(load(meta),load(replay),strict=True):
            assert (p["episode"],p["q"])==(r["episode"],r["q"])
            valid=np.array([x is not None for x in p["arms"]])
            win=(np.asarray(r["first"])>0).astype(int)
            assert np.all(win[:,~valid]==1)
            all_rows.append(dict(task=task,valid=valid,win=win,arms=p["arms"]))
        local=all_rows[start:]
        task_summary[task]=dict(matched=int(sum(r["valid"].sum() for r in local)),n=2*len(local),
                                passed=sum((r["win"].sum(1) for r in local)).tolist())
        actual.extend(actual_search(task))
    measures=np.array([[r["win"][0].sum()-r["win"][1].sum(),r["valid"].sum()] for r in all_rows])
    rng=np.random.default_rng(791329)
    w=np.ones((8001,len(all_rows)))
    for t in TASKS:
        ix=np.flatnonzero([r["task"]==t for r in all_rows])
        w[1:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),8000)
    diff,valid=(w@measures).T
    def stat(arr):
        return [float(arr[0]),*np.quantile(arr[1:],[.025,.975]).tolist()]
    ds=[x for r in all_rows for x in r["arms"] if x is not None]
    win=np.hstack([r["win"] for r in all_rows])
    scale,cos=np.array(actual).T
    result=dict(per_task=task_summary,n=int(win.shape[1]),matched=len(ds),win=win.sum(1).tolist(),
                protect_only=int((win[0]>win[1]).sum()),erase_only=int((win[0]<win[1]).sum()),
                effect=stat(diff/(2*len(all_rows))),matched_effect=stat(diff/valid),
                radius=dict(Counter(x["radius"] for x in ds)),
                max_relative_gap=max(abs(x["terminal"][0]-x["terminal"][1])/(x["original"]-max(x["terminal"])) for x in ds),
                actual_rms_quartiles=np.quantile(scale,[.25,.5,.75]).tolist(),
                actual_descent_cos_quartiles=np.quantile(cos,[.25,.5,.75]).tolist(),actual_n=len(cos))
    (DEST/"matched-results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result)


if __name__=="__main__":
    report()
