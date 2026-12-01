"""Audit the primary forecast on the new cohort and the paired physical intervention."""
import hashlib
import json
from pathlib import Path

import numpy as np

from factual_support import TASKS, auc_pairs

ROOT = Path(__file__).resolve().parent/"factual-support"
PRIMARY = "decoded_motion"
KEYS = (PRIMARY,"native_motion","visual_motion","risk_full","risk_actions","action_projection")


def load(path):
    return json.loads(path.read_text())


def interval(v):
    return np.quantile(v,[.025,.975]).tolist()


def cluster_weights(groups,rng):
    _,ids=np.unique(groups,return_inverse=True)
    n=int(ids.max()+1)
    return rng.multinomial(n,np.ones(n)/n,size=5000)[:,ids]


def forecast(task, rng):
    folder=ROOT/task
    blob=(folder/"scores.json").read_bytes()
    sha=hashlib.sha256(blob).hexdigest()
    assert sha==(folder/"frozen-sha256.txt").read_text()==(folder/"prediction-sha256.txt").read_text()
    scores=json.loads(blob)
    physics=load(folder/"factual-support-progress.json")
    kept=[]
    for i,(p,r) in enumerate(zip(scores,physics,strict=True)):
        assert p["q"]==r["q"]==i and p["episode"]==r["episode"]
        assert np.isclose(p["native_motion"],r["native_motion"])
        if r["logged"]:
            kept.append((p,r))
    y=np.array([r["failed"] for _,r in kept],dtype=bool)
    n1=int(y.sum())
    n0=len(y)-n1
    result=dict(total=len(scores),eligible=len(y),failures=n1)
    high=np.array([p[PRIMARY]>1 for p,_ in kept])
    result["tolerance_groups"]=dict(low=[int(y[~high].sum()),int((~high).sum())],
                                    high=[int(y[high].sum()),int(high.sum())])
    paired={}
    if n1 and n0:
        p=rng.integers(n1,size=(5000,n1))
        n=rng.integers(n0,size=(5000,n0))
        weights=None
        if task=="pusht":
            with np.load(folder/"observations.npz") as d:
                _,group=np.unique(d["state"][-len(scores):],axis=0,return_inverse=True)
            group=group[[r["q"] for _,r in kept]]
            weights=cluster_weights(group,rng)
            valid=(weights[:,y].sum(1)>0)&(weights[:,~y].sum(1)>0)
            result["bootstrap_valid_fraction"]=float(valid.mean())
            if not valid.all():
                weights=weights[rng.choice(np.flatnonzero(valid),5000,replace=True)]
        out={}
        for k in KEYS:
            v=np.array([s[k] for s,_ in kept])
            mat=auc_pairs(v,y)
            if weights is None:
                paired[k]=mat[p[:,:,None],n[:,None,:]].mean((1,2))
            else:
                paired[k]=np.einsum("ij,jk,ik->i",weights[:,y],mat,weights[:,~y])/(weights[:,y].sum(1)*weights[:,~y].sum(1))
            lo,hi=np.array_split(np.argsort(v,kind="stable"),2)
            out[k]=dict(auc=float(mat.mean()),ci=interval(paired[k]),
                        low=[int(y[lo].sum()),len(lo)],high=[int(y[hi].sum()),len(hi)])
            if k==PRIMARY:
                groups=group if task=="pusht" else np.arange(len(v))
                loo=[]
                for g in np.unique(groups):
                    pick=groups!=g
                    if y[pick].any() and (~y[pick]).any():
                        loo.append(float(auc_pairs(v[pick],y[pick]).mean()))
                out[k]["leave_one_independent_unit_out_range"]=[min(loo),max(loo)] if loo else []
        result["scores"]=out
    return result,paired


def mechanism(task,split,rng):
    rows=[r for r in load(ROOT/task/(split+"-progress.json")) if r["logged"]]
    active=[r for r in rows if r["outside"]]
    passive=[r for r in rows if not r["outside"]]
    detail=dict(eligible=len(rows),outside=len(active),fail_outside=sum(r["failed"] for r in active),
                fail_inside=sum(r["failed"] for r in passive),inside=len(passive))
    if not active:
        return detail,None
    a=np.array([r["own"]-r["initial"] for r in active])
    b=np.array([np.mean(r["donors"])-r["initial"] for r in active])
    diff=a-b
    idx=rng.integers(len(active),size=(5000,len(active)))
    boot=diff[idx].mean(axis=1)
    if task=="pusht" and split=="factual-support":
        w=cluster_weights([r["episode"]//101 for r in active],rng)
        boot=(w@diff)/w.sum(axis=1)
    detail.update(own=float(a.mean()),foreign=float(b.mean()),difference=float(diff.mean()),
                  ci=interval(boot),own_regressive=int((a>0).sum()))
    return detail,boot


def generic_risk(task,rng):
    folder=ROOT/task
    scores=load(folder/"scores.json")
    physics=load(folder/"factual-support-progress.json")
    rows=[(s,r) for s,r in zip(scores,physics,strict=True) if r["logged"]]
    order=np.argsort([s[PRIMARY] for s,r in rows],kind="stable")
    low,high=np.array_split(order,2)
    own=np.array([r["failed"] for _,r in rows],dtype=float)
    foreign=np.array([np.mean(r["donor_fail"]) for _,r in rows])
    w=cluster_weights([s["episode"]//101 if task=="pusht" else i for i,(s,_) in enumerate(rows)],rng)
    keep=(w[:,low].sum(1)>0)&(w[:,high].sum(1)>0)
    w=w[keep]
    def contrast(values):
        return float(values[high].mean()-values[low].mean())
    delta=own-foreign
    boot=(w[:,high]@delta[high])/w[:,high].sum(1)-(w[:,low]@delta[low])/w[:,low].sum(1)
    boot=boot if len(boot)==5000 else rng.choice(boot,5000,replace=True)
    return dict(own=contrast(own),foreign=contrast(foreign),difference=contrast(delta),
                ci=interval(boot)),boot


def main():
    rng=np.random.default_rng(731550)
    task_results={}
    draws=[]
    for t in TASKS:
        res,boot=forecast(t,rng)
        task_results[t]=res
        if boot:
            draws.append(boot)
    macro={}
    valid=[v["scores"] for v in task_results.values() if "scores" in v]
    for k in KEYS:
        macro[k]=dict(auc=float(np.mean([v[k]["auc"] for v in valid])),
                      ci=interval(np.mean([b[k] for b in draws],axis=0)))
    macro[PRIMARY]["sensitivity_98_75_percent"]=np.quantile(np.mean([b[PRIMARY] for b in draws],axis=0),
                                                           [.00625,.99375]).tolist()
    for k in ("visual_motion","risk_full"):
        d=np.mean([b[PRIMARY]-b[k] for b in draws],axis=0)
        macro["primary_minus_"+k]=dict(diff=macro[PRIMARY]["auc"]-macro[k]["auc"],ci=interval(d))
    passed=(len(draws)==4 and macro[PRIMARY]["ci"][0]>.5 and all(v[PRIMARY]["auc"]>.5 for v in valid))
    effects={}
    for split in ("task-units","factual-support"):
        rows={}
        samples=[]
        for t in TASKS:
            detail,boot=mechanism(t,split,rng)
            rows[t]=detail
            if boot is not None:
                samples.append(boot)
        effects[split]=dict(tasks=rows,macro=float(np.mean([r["difference"] for r in rows.values() if "difference" in r])),
                            ci=interval(np.mean(samples,axis=0)),represented=len(samples))
    gen={}
    gboot=[]
    for task in TASKS:
        detail,boot=generic_risk(task,rng)
        gen[task]=detail
        gboot.append(boot)
    generic=dict(tasks=gen,difference=float(np.mean([r["difference"] for r in gen.values()])),
                 ci=interval(np.mean(gboot,axis=0)))
    result=dict(tasks=task_results,macro=macro,primary_passed=passed,mechanism=effects,generic_risk=generic)
    (ROOT/"confirmation.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(dict(macro=macro,passed=passed,mechanism=effects["factual-support"]),indent=2))


if __name__=="__main__":
    main()
