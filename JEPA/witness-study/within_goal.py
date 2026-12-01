"""Audit what an endpoint-only warning can distinguish for two successful plans."""
import json
from pathlib import Path

import numpy as np

from factual_support import COHORTS, ROOT, TASKS, auc_pairs, kernel, recorded, squared_distance


def evidence(task, split, shifted):
    folder=ROOT/split/task
    filename="placement-results.json" if shifted else "placement-unshifted-results.json"
    rows=json.loads((folder/filename).read_text())
    held=[np.load(folder/("placement-"+side)/"observations.npz") for side in ("early","late")]
    a,b=held
    for key in ("start","goal","eps"):
        np.testing.assert_array_equal(a[key],b[key])
    np.testing.assert_array_equal(np.roll(a["actions"],5,axis=1),b["actions"])
    assert len(rows)==len(a["eps"])
    keep_eps=set(a["eps"])
    refs=[]
    for src in COHORTS:
        r=recorded(task,ROOT/src/task)
        refs.append({k:v[[ep not in keep_eps for ep in r["episode"]]] for k,v in r.items()})
    train={k:np.concatenate([ref[k] for ref in refs]) for k in refs[0]}
    assert keep_eps.isdisjoint(train["episode"])
    metric=0
    for key in ("start","goal"):
        d=squared_distance(train[key],train[key])
        metric=metric+squared_distance(a[key],train[key])/np.median(d[np.triu_indices(len(d),1)])
    ii,w=kernel(metric)
    original=np.load(folder/"observations.npz")
    from task_units import error_units, readout
    sources=[ROOT/"prospective"/task]
    if split=="replication":
        sources.append(ROOT/"timing"/task)
    for src in sources:
        assert keep_eps.isdisjoint(recorded(task,src)["episode"])
    decode=readout(task,sources)
    endpoint_score=error_units(task,decode(a["goal"]),decode(a["start"]),local=True)
    scores=[]
    for batch in held:
        action=((batch["actions"]-original["mean"])/original["sd"]).reshape(len(rows),-1)
        # Expected deviation from actions of similar factual start-goal pairs.
        local=np.mean((action[:,None]-train["actions"][ii])**2,axis=2)
        scores.append((w*local).sum(1))
    discordant=correct=ties=0
    for j,row in enumerate(rows):
        if row["early_success"]!=row["late_success"]:
            discordant+=1
            hi=scores[1][j]-scores[0][j]
            if hi==0: ties+=1
            elif (hi>0)==bool(row["early_success"]): correct+=1
    failures=np.asarray([[not r["early_success"],not r["late_success"]] for r in rows])
    labels=failures.ravel()
    pairs=int(labels.sum()*(~labels).sum())
    out=dict(eligible=len(rows),discordant=discordant,failures=int(labels.sum()),
             action_correct=correct,action_ties=ties)
    if pairs:
        out["endpoint_auc"]=float(auc_pairs(np.repeat(endpoint_score,2),labels).mean())
        out["oracle_ceiling"]=1-discordant**2/(2*pairs)
        empirical=auc_pairs(np.repeat(failures.mean(1),2),labels)
        np.testing.assert_allclose(empirical.mean(),out["oracle_ceiling"])
    return out


if __name__=="__main__":
    result={}
    for split,shifted,key in [("timing",True,"discovery"),("replication",True,"replication"),
                              ("replication",False,"original_noise")]:
        table={t:evidence(t,split,shifted) for t in TASKS}
        total={k:sum(r[k] for r in table.values()) for k in ("eligible","discordant","failures","action_correct","action_ties")}
        pairs=total["failures"]*(2*total["eligible"]-total["failures"])
        total["pooled_oracle_ceiling"]=1-total["discordant"]**2/(2*pairs)
        valid=[r["endpoint_auc"] for r in table.values() if "endpoint_auc" in r]
        total["endpoint_macro"]=float(np.mean(valid))
        total["auc_tasks"]=len(valid)
        result[key]=dict(tasks=table,total=total)
        print(key,total)
    dest=ROOT/"factual-support"/"same-goal.json"
    dest.write_text(json.dumps(result,indent=2))
