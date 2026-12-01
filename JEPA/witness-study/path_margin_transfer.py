"""Apply a fixed two-image allocation rule to disjoint archived natural plans."""
import hashlib
import json
import sys

import numpy as np

from gradient_conflict import first
from path_margin import OUT,ROOT,group
from path_margin_report import auc,describe,weights
from physics import environment
from task_units import FIELD,decode_state,encode_state,error_units,load,native
from conditional_support import distance,scale

COHORTS = ("prospective","task-units")


def seal(task):
    packs = [load(ROOT/b/task) for b in COHORTS]
    ids = [{group(task,int(e)) for e in p["eps"]} for p in packs]
    assert ids[0].isdisjoint(ids[1])
    ref = load(ROOT/"factual-support"/task)
    selected = [i for i,e in enumerate(ref["eps"]) if group(task,int(e)) not in ids[0]|ids[1]]
    assert len(selected)>=8
    keys = [v for i in selected for v in (2*i,2*i+1)]
    z = np.stack([ref["start"][selected],ref["goal"][selected]],axis=1).reshape(len(keys),-1)
    target = encode_state(task,native(task,ref[FIELD[task]][keys]))
    mean = target.mean(0)
    bandwidth = scale(z)
    fit = np.linalg.solve(np.exp(-distance(z,z)/bandwidth)+.01*np.eye(len(keys)),target-mean)
    def decode(x):
        return decode_state(task,np.exp(-distance(x,z)/bandwidth)@fit+mean)
    rows = []
    for b,pack in zip(COHORTS,packs,strict=True):
        eps = pack["eps"]
        n = len(eps)
        states = native(task,pack[FIELD[task]][:2*n])
        scores = error_units(task,decode(pack["goal"]),decode(pack["start"]),local=True)
        measured = error_units(task,states[1::2],states[::2],local=True)
        rows.extend(dict(task=task,batch=b,q=i,episode=int(e),group=group(task,int(e)),score=float(s),physical=float(t))
                    for i,(e,s,t) in enumerate(zip(eps,scores,measured,strict=True)))
    dest = OUT/f"transfer-{task}.json"
    assert not dest.exists()
    blob = json.dumps(dict(calibration=len(selected),rows=rows),allow_nan=False).encode()
    dest.write_bytes(blob)
    dest.with_suffix(".sha256").write_text(hashlib.sha256(blob).hexdigest())


def replay(task):
    dest = OUT/f"transfer-{task}.json"
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==dest.with_suffix(".sha256").read_text()
    rows = json.loads(dest.read_bytes())["rows"]
    env,push = environment(task)
    for b in COHORTS:
        p = ROOT/b/task
        pack = load(p)
        plans = np.load(p/"cem-actions.npy")
        applied = [r for r in rows if r["batch"]==b]
        for r,a,plan in zip(applied,pack["actions"],plans,strict=True):
            q = r["q"]
            assert pack["eps"][q]==r["episode"]
            r["steps"] = [first(task,env,push,pack,q,x) for x in (a,plan,(a+plan)/2)]
    (OUT/f"transfer-{task}-paths.json").write_text(json.dumps(rows,allow_nan=False))
    print(task,len(rows),"validated",flush=True)


def stats(rows):
    screened = len(rows)
    rows = [r for r in rows if r["steps"][0]]
    w = weights(rows)
    full,half = (np.array([r["steps"][1:] for r in rows])>0).T
    y = ~full
    value = half.astype(float)-full
    total = w.sum(1)
    metrics = dict(full=w@full/total,all_half=w@half/total,random_half=w@(full+.5*value)/total)
    for method in ("score","physical"):
        score = np.array([r[method] for r in rows])
        outcome,gain,upper_fail,lower_fail = [],np.zeros(len(w)),np.zeros(len(w)),np.zeros(len(w))
        for task in sorted({r["task"] for r in rows}):
            ids = np.array([i for i,r in enumerate(rows) if r["task"]==task])
            outcome.append(auc(y[ids],score[ids],w[:,ids]))
            remaining = w[:,ids].sum(1)/2
            for level in np.unique(score[ids])[::-1]:
                tied = ids[score[ids]==level]
                wt = w[:,tied]
                mass = wt.sum(1)
                take = np.minimum(remaining,mass)
                frac = np.divide(take,mass,out=np.zeros_like(take),where=mass>0)
                gain += frac*(wt@value[tied])
                upper_fail += frac*(wt@y[tied])
                lower_fail += (1-frac)*(wt@y[tied])
                remaining -= take
        metrics[method+"_over_random"] = (gain-.5*(w@value))/total
        metrics[method+"_upper_minus_lower_failure"] = 2*(upper_fail-lower_fail)/total
        macro = np.mean(outcome,axis=0)
        if np.isfinite(macro[0]):
            metrics[method+"_auc"] = macro
    return dict(screened=screened,n=len(rows),failed=int(y.sum()),rescued=int((half&y).sum()),
                lost=int((full&~half).sum()),metrics={k:describe(v) for k,v in metrics.items()})


def summarize():
    rows = [r for p in sorted(OUT.glob("transfer-*-paths.json")) for r in json.loads(p.read_bytes())]
    assert len(rows)==384
    out = {}
    for b in COHORTS:
        selected = [r for r in rows if r["batch"]==b]
        out[b] = stats(selected)
        out[b]["tasks"] = {t:stats([r for r in selected if r["task"]==t]) for t in sorted({r["task"] for r in selected})}
    (OUT/"transfer-results.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    if sys.argv[1]=="report":
        summarize()
    else:
        {"seal":seal,"replay":replay}[sys.argv[1]](sys.argv[2])
