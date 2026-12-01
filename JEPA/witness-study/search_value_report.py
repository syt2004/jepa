"""Audit both budgets and compare the learned switch to task- and direction-only controls."""
import hashlib
import json

import numpy as np

from path_margin_report import describe,weights
from time_warning import DEST,TASKS,read


def completed():
    rows=[]
    for task in TASKS:
        folder=DEST/("value-"+task)
        gate=folder/"optional-forecast.json"
        assert hashlib.sha256(gate.read_bytes()).hexdigest()==gate.with_suffix(".sha256").read_text()
        choices=read(gate)
        for name,digest in read(folder/"seal.json")["files"].items():
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
        for r,pred in zip(read(folder/"forecast.json"),choices["outcomes"],strict=True):
            result=folder/f"result-{r['i']}.json"
            assert (folder/"seal.json").stat().st_mtime<=result.stat().st_mtime
            after=read(result)
            assert after["episode"]==r["episode"]==pred["episode"]
            rows.append(dict(**r,task=task,after=after["full"],p=pred["p"],search=pred["search"],
                             prior_search=choices["prior_search"]))
    assert len(rows)==64
    return rows


def borrow_contrast(rows,w,decisions,effect):
    difference=np.zeros(len(w))
    valid=np.ones(len(w),bool)
    for i,r in enumerate(rows):
        others=[j for j,s in enumerate(rows) if r["task"]==s["task"] and r["group"]!=s["group"]]
        mass=w[:,others].sum(1)
        valid&=(mass>0)|(w[:,i]==0)
        peer=np.divide(w[:,others]@decisions[others],mass,out=np.zeros(len(w)),where=mass>0)
        difference+=w[:,i]*(decisions[i]-peer)*effect[i]
    difference[~valid]=np.nan
    return describe(difference) if np.isfinite(difference[1:]).any() else None


def select(rows,mode):
    if mode=="retention":
        rows=[r for r in rows if all(r["before"])]
    w=weights(rows)
    w/=w.sum(1,keepdims=True)
    y=(np.array([r["after"] for r in rows])>0).astype(float)
    base=(np.array([r["before"] for r in rows])>0).astype(float)
    cost=np.array([r["cost"] for r in rows])
    to_left=1-2*np.array([r["left"] for r in rows])
    low=np.sign(cost[:,1]-cost[:,0])
    if mode=="retention":
        random=y.mean(1)
        effect=(y[:,0]-y[:,1])/2
        simple=low
    else:
        random=(base+y).mean(1)/2
        net=y-base
        effect=(net[:,0]-net[:,1])/4
        simple=-low
    result=dict(n=len(rows),random=describe(w@random),always_left=describe(w@(random+to_left*effect)),
                always_right=describe(w@(random-to_left*effect)),oracle=describe(w@(random+abs(effect))),
                always_keep=describe(w@base.mean(1)),always_search=describe(w@y.mean(1)))
    for label,v in (("fitted",np.sign([r[mode] for r in rows])),("raw",simple)):
        result[label]=dict(success=describe(w@(random+v*effect)),gain=describe(w@(v*effect)),
                           versus_simple=describe(w@((v-simple)*effect)),
                           versus_borrowed=borrow_contrast(rows,w,v*to_left,effect*to_left),
                           correct=int((v*effect>0).sum()),wrong=int((v*effect<0).sum()),
                           ties=int((effect==0).sum()))
    return result


def one_execution(rows):
    w=weights(rows)
    w/=w.sum(1,keepdims=True)
    p=np.array([r["p"] for r in rows])
    b=(np.array([r["before"] for r in rows])>0).astype(float)
    y=(np.array([r["after"] for r in rows])>0).astype(float)
    gate=np.array([r["search"] for r in rows])
    prior=np.array([r["prior_search"] for r in rows])
    v=np.sign(p[:,0]-p[:,1])
    keep=b.mean(1)+v[:,0]*(b[:,0]-b[:,1])/2
    search=y.mean(1)+v[:,1]*(y[:,0]-y[:,1])/2
    keep_search_arm=b.mean(1)+v[:,1]*(b[:,0]-b[:,1])/2
    switched=np.where(gate,search,keep)
    return dict(n=len(rows),searched=int(gate.sum()),success=describe(w@switched),only_keep=describe(w@keep),
                only_search=describe(w@search),prior_gate=describe(w@np.where(prior,search,keep)),
                over_keep=describe(w@(switched-keep)),over_search=describe(w@(switched-search)),
                over_prior=describe(w@(switched-np.where(prior,search,keep))),
                over_borrowed=borrow_contrast(rows,w,gate.astype(float),search-keep),
                selected_same_arm_search_effect=describe(w@(gate*(search-keep_search_arm))),
                selected_keep_to_search_rescues=float((gate*(1-keep)*search).sum()),
                selected_keep_to_search_losses=float((gate*keep*(1-search)).sum()),
                initially_failed=int((b==0).sum()),rescued=int(((b==0)&(y==1)).sum()),
                initially_successful=int((b==1).sum()),damaged=int(((b==1)&(y==0)).sum()))


if __name__=="__main__":
    rows=completed()
    result={}
    for name in ("all",*TASKS):
        subset=[r for r in rows if name=="all" or name==r["task"]]
        result[name]=dict(retention=select(subset,"retention"),gain=select(subset,"gain"),optional=one_execution(subset))
    (DEST/"value-replication.json").write_text(json.dumps(result,indent=2,allow_nan=False))
