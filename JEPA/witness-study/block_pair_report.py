"""Compare warnings conditional on one physical start, goal, budget and seed."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from factual_support import TASKS

ROOT=Path(__file__).resolve().parent/"factual-support"
KEYS=("score","random","smooth","cost","always_reversed","endpoint")


def collect(task):
    rows=json.loads((ROOT/task/"pair-results.json").read_text())
    meta=json.loads((ROOT/task/"pair-eligibility.json").read_text())
    original=sum(r["original"] for r in meta)
    assert len(rows)==sum(r["accepted"] for r in meta)
    diff=[]
    for row in rows:
        a,b=row["original"],row["reversed"]
        assert a["q"]==b["q"] and a["episode"]==b["episode"]
        fail=int(a["success"])-int(b["success"])
        pred={k:b[k]-a[k] for k in KEYS[:4]}
        pred.update(always_reversed=1.,endpoint=0.)
        wins=[.5+.5*np.sign(pred[k])*fail for k in KEYS]
        diff.append(dict(group=int(a["episode"]//101 if task=="pusht" else a["q"]),
                         discord=bool(fail),reverse_failed=fail==1,close=max(row["initial"])<=.25,
                         win=wins,original_success=a["success"],reversed_success=b["success"]))
    return len(meta),original,diff


def stats(rows):
    valuable=[r for r in rows if r["discord"]]
    wins=np.asarray([r["win"] for r in valuable],dtype=float).reshape(-1,len(KEYS))
    return dict(n=len(rows),discordant=len(valuable),original_failed=sum(not r["original_success"] for r in rows),
                reversed_failed=sum(not r["reversed_success"] for r in rows),
                only_reversed_failed=sum(r["reverse_failed"] for r in valuable),
                correct={k:float(wins[:,i].sum()) for i,k in enumerate(KEYS)})


def compare(cohorts):
    all_rows=[r for rows in cohorts.values() for r in rows]
    out=stats(all_rows)
    if not out["discordant"]:
        return out
    rng=np.random.default_rng(611439)
    marks=[]
    boots=np.zeros((10000,len(KEYS)+1))
    for task,rows in cohorts.items():
        groups={}
        for r in rows:
            groups.setdefault(r["group"],[]).append(r)
        vals=[]
        for sub in groups.values():
            result=stats(sub)
            v=[result["correct"][k] for k in KEYS]
            vals.append([result["discordant"],*v])
            if result["discordant"]:
                marks.append(2*v[0]-result["discordant"])
        if vals:
            val=np.asarray(vals)
            sel=rng.integers(len(val),size=(len(boots),len(val)))
            boots+=val[sel].sum(1)
    boots=boots[boots[:,0]>0]
    frac=boots[:,1:]/boots[:,:1]
    out["valid_bootstraps"]=len(boots)
    out["accuracy"]={k:dict(value=out["correct"][k]/out["discordant"],
                              ci=np.quantile(frac[:,i],[.025,.975]).tolist()) for i,k in enumerate(KEYS)}
    observed=sum(marks)
    if len(marks)<=18:
        count=0
        for signs in product([-1,1],repeat=len(marks)):
            count+=int(abs(np.dot(marks,signs))>=abs(observed))
        p=count/(2**len(marks))
    else:
        dist=rng.choice([-1,1],size=(50000,len(marks)))@np.array(marks)
        p=(1+(np.abs(dist)>=abs(observed)).sum())/(1+len(dist))
    out["two_sided_sign_flip_p"]=float(p)
    out["discordant_independent_groups"]=len(marks)
    out["primary_minus_always_reversed_ci"]=np.quantile(frac[:,0]-frac[:,KEYS.index("always_reversed")],[.025,.975]).tolist()
    return out


if __name__=="__main__":
    cohort={}
    tasks={}
    for task in TASKS:
        n,valid,rows=collect(task)
        cohort[task]=rows
        tasks[task]=dict(attempted=n,original_eligible=valid,**stats(rows))
    res=dict(tasks=tasks,all=compare(cohort),
             close=compare({k:[r for r in rows if r["close"]] for k,rows in cohort.items()}))
    (ROOT/"paired-confirmation.json").write_text(json.dumps(res,indent=2,allow_nan=False))
    print(json.dumps(res["all"],indent=2))
