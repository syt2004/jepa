"""Audit one fixed cost-gap confidence rule, preserving episode clusters across archived constructions."""
import json
import sys

import numpy as np

from path_margin_report import describe,weights
from time_warning import DEST,ROOT,TASKS,read
from time_warning_report import load_runs


def history():
    rows=[]
    def add(task,batch,r,cost,runs):
        y=np.array(runs)
        assert y.ndim==2 and y.shape[1]==2
        rows.append(dict(task=task,batch=batch,episode=r["episode"],
                         group=r["episode"]//101 if task=="pusht" else r["episode"],
                         cost=cost,difference=((y[:,0]>0).astype(int)-(y[:,1]>0)).tolist()))
    for task in TASKS:
        source=ROOT/"first-hit"/task
        scores=read(source/"forecast.json")["scores"]
        for batch in ("equal-source","mean-edit"):
            for r,f in zip(read(source/f"paths-{batch}.json"),scores[batch],strict=True):
                assert r["episode"]==f["episode"] and all(a["first"]>0 for a in r["before"])
                add(task,batch,r,f["terminal"],[[a["first"] for a in seed] for seed in r["after"]])
        for name,dirname,seeds in (("suffix-discovery","suffix-"+task,[None]),
                                   ("suffix-repeat","repeat-"+task,[691207,347843]),
                                   ("saturation",task,[294163,856721])):
            folder=DEST/dirname
            if not (folder/"forecast.json").exists():
                assert name=="saturation" and task in ("cube","pusht")
                continue
            for r in read(folder/"forecast.json"):
                if "index" not in r:
                    continue
                identifier=r["q"] if name=="saturation" else r["index"]
                after=[read(folder/(f"search-{identifier}.json" if seed is None else f"search-{seed}-{identifier}.json")) for seed in seeds]
                assert all(a["episode"]==r["episode"] for a in after)
                if name=="saturation":
                    cost=after[0]["costs"][:2]
                    np.testing.assert_allclose(cost,after[1]["costs"][:2])
                else:
                    cost=r["costs"] if name=="suffix-discovery" else r["cost"]
                add(task,name,r,cost,[a["first"] for a in after])
    for r in load_runs():
        if all(r["before"]):
            add(r["task"],"original-vs-rotated",r,np.expm1(r["cost"]).tolist(),[r["full"]])
    return rows


def summarize(rows):
    w=weights(rows)
    total=w.sum(1)
    cost=np.log1p([r["cost"] for r in rows])
    vote=np.sign(cost[:,1]-cost[:,0])
    score=np.abs(cost[:,1]-cost[:,0])
    signed=np.array([v*np.mean(r["difference"])/2 for r,v in zip(rows,vote,strict=True)])
    high=np.zeros(len(w))
    for task,batch in {(r["task"],r["batch"]) for r in rows}:
        ids=np.array([i for i,r in enumerate(rows) if r["task"]==task and r["batch"]==batch])
        remaining=w[:,ids].sum(1)/2
        for level in np.unique(score[ids])[::-1]:
            subset=ids[score[ids]==level]
            mass=w[:,subset].sum(1)
            taken=np.minimum(mass,remaining)
            frac=np.divide(taken,mass,out=np.zeros_like(mass),where=mass>0)
            high+=frac*(w[:,subset]@signed[subset])
            remaining-=taken
        np.testing.assert_allclose(remaining,0)
    all_gain=w@signed/total
    return dict(n=len(rows),groups=len({(r["task"],r["group"]) for r in rows}),
                seeds=sum(len(r["difference"]) for r in rows),
                discordant=int(sum(np.abs(r["difference"]).sum() for r in rows)),
                correct=int(sum((v*np.array(r["difference"])>0).sum() for r,v in zip(rows,vote,strict=True))),
                use_everywhere=describe(all_gain),use_on_high_half=describe(high/total),
                targeted_over_random_coverage=describe(high/total-.5*all_gain),
                high_minus_low_gain=describe(4*high/total-2*all_gain))


if __name__=="__main__":
    if sys.argv[1]=="historical":
        rows=history()
    else:
        from search_value_report import completed
        rows=[dict(task=r["task"],group=r["group"],batch="fresh",cost=r["cost"],
                   difference=[int(r["after"][0]>0)-int(r["after"][1]>0)]) for r in completed() if all(r["before"])]
    out={"all":summarize(rows)}
    if sys.argv[1]=="historical":
        discovery={(r["task"],r["group"]) for r in rows if r["batch"]=="suffix-discovery"}
        out["exclude_discovery_groups"]=summarize([r for r in rows if (r["task"],r["group"]) not in discovery])
    for b in sorted({r["batch"] for r in rows}):
        out[b]=summarize([r for r in rows if r["batch"]==b])
    for t in TASKS:
        out[t]=summarize([r for r in rows if r["task"]==t])
    (DEST/f"cost-confidence-{sys.argv[1]}.json").write_text(json.dumps(out,indent=2,allow_nan=False))
