"""A planner that returns the same physical plan for either initialization."""
import json
import sys

import numpy as np

from alias_start import OUT,dump,load
from gradient_conflict import first
from path_margin_report import describe,weights
from physics import environment
from search_value_report import completed
from time_warning import TASKS
from time_warning_report import load_runs


def replay(task):
    folder=OUT/("value-"+task)
    with np.load(OUT.parent/"timing"/task/"observations.npz") as z:
        p=dict(z)
    env,push=environment(task)
    rows=[]
    for r in load(folder/"forecast.json"):
        after=load(folder/f"result-{r['i']}.json")
        assert r["episode"]==after["episode"]==p["eps"][r["q"]]
        times=[[first(task,env,push,p,r["q"],np.asarray(u)) for branch in (0,1)] for u in after["actions"]]
        np.testing.assert_array_equal(times,np.repeat(np.array(after["full"])[:,None],2,axis=1))
        rows.append(dict(episode=r["episode"],common_a=times[0],common_b=times[1]))
    dump(folder/"common-output-replays.json",rows)


def check(rows,rule):
    w=weights(rows)
    w/=w.sum(1,keepdims=True)
    before=(np.array([r["before"] for r in rows])>0).astype(float)
    after=(np.array([r["full"] for r in rows])>0).astype(float)
    d0=before[:,0]-before[:,1]
    d1=after[:,0]-after[:,1]
    if rule=="fitted":
        v=np.sign([r["gain"] for r in rows])
    else:
        v=np.sign([r["cost"][0]-r["cost"][1] for r in rows])
    observed=v*(d1-d0)/4
    null=-v*d0/4
    specific=v*d1/4
    np.testing.assert_allclose(observed,null+specific)
    # Construct each policy from actual potential outcomes, independently of the difference identity.
    for j in (0,1):
        common=after[:,j]
        a=(common+before[:,1])/2
        b=(before[:,0]+common)/2
        np.testing.assert_allclose(((1+v)*a+(1-v)*b)/2-(a+b)/2,null)
    assert np.all(d1*(d1-d0)>=0)
    assert np.all((d1-d0)[d0!=0]*d0[d0!=0]<=0)
    breakdown={}
    for name,mask in {"both_tie":(d0==0)&(d1==0),"initial_only":(d0!=0)&(d1==0),
                      "searched_only":(d0==0)&(d1!=0),"same_order":(d0*d1>0),"reversed":(d0*d1<0)}.items():
        breakdown[name]=dict(n=int(mask.sum()),gain_contribution=describe(w@(mask*observed)))
    return dict(n=len(rows),real=describe(w@observed),common=describe(w@null),real_minus_common=describe(w@specific),
                cases=breakdown)


def repetitions(rows):
    same=[r for r in rows if all(r["before"])]
    w=weights(same)
    w/=w.sum(1,keepdims=True)
    out={}
    for rule in ("raw","fitted"):
        v=np.sign([r["retention"] if rule=="fitted" else r["cost"][1]-r["cost"][0] for r in same])
        hits=np.array([[r["full"],r["repeat"][0]] for r in same])>0
        d=hits[:,:,0].astype(int)-hits[:,:,1]
        out[rule]=dict(questions=len(same),correct=(v[:,None]*d>0).sum(0).tolist(),discordant=(d!=0).sum(0).tolist(),
                       both_agree=int((d.prod(1)>0).sum()),both_reverse=int((d.prod(1)<0).sum()),
                       gain=describe(w@(v*d.mean(1)/2)))
    mixed=[]
    for r in rows:
        if sum(t>0 for t in r["before"])!=1:
            continue
        runs=np.array([r["full"],*r["repeat"]])>0
        old=int(r["before"][1]>0)
        gap=runs[:,old].astype(int)-runs[:,1-old]
        mixed.append(dict(task=r["task"],episode=r["episode"],advantage_of_original_success=gap.tolist(),
                          strict_empirical_reversal=bool(0<gap.sum()<len(gap))))
    return dict(retention=out,mixed=mixed)


def report(mode):
    if mode=="discovery":
        rows=load_runs()
        rules=["raw"]
    else:
        rows=completed()
        for r in rows:
            folder=OUT/("value-"+r["task"])
            paired=load(folder/"common-output-replays.json")[r["i"]]
            assert paired["episode"]==r["episode"] and [paired["common_a"][0],paired["common_b"][0]]==r["after"]
            r["full"]=r["after"]
            r["repeat"]=[]
            for seed in (349129,717449):
                success=sum(k>0 for k in r["before"])
                if success==0 or (seed==717449 and success!=1):
                    continue
                record=load(folder/f"repeat-{seed}-{r['i']}.json")
                assert record["episode"]==r["episode"]
                r["repeat"].append(record["full"])
        rules=["raw","fitted"]
    result={k:{label:check([r for r in rows if label=="all" or all(r["before"])],k)
               for label in ("all","both_successful")} for k in rules}
    if mode!="discovery":
        result["repetitions"]=repetitions(rows)
    (OUT/f"common-output-{mode}.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report(sys.argv[2])
    else:
        replay(sys.argv[1])
