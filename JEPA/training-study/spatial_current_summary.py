"""Paired seed-by-start intervals; each environment keeps its original physical units."""
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent


def load(stem,task):
    return json.loads((ROOT/f"spatial-current-{stem}{task}.json").read_bytes())


def paired(rows,mode,ref,endpoint,field):
    a=[s[endpoint] for s in rows[mode]]
    b=[s[endpoint] for s in rows[ref]]
    va=np.asarray([s[field] for s in a])
    vb=np.asarray([s[field] for s in b])
    ns,n=va.shape
    d=np.array(a[0]["count"]) if field=="correct" else np.ones(n)
    if field=="correct":
        assert all(np.array_equal(s["count"],d) for s in a+b)
    rng=np.random.default_rng(9227)
    scale=100. if field=="correct" else 1.
    si=rng.integers(ns,size=(5000,ns))
    ix=rng.integers(n,size=(5000,n))
    diff=va-vb
    norm=d[ix].sum(1)
    ok=norm>0
    change=scale*diff[si[:,:,None],ix[:,None,:]].mean(1).sum(1)[ok]/norm[ok]
    return [float(scale*diff.mean(0).sum()/d.sum()),*np.percentile(change,[2.5,97.5]).tolist()]


def summary(task):
    old=load("train-",task)
    cross=load("cross-",task)
    new=load("confirm-",task)
    assert all(old[k]==cross[k] for k in ("train","held","seeds","steps"))
    assert set(old["held"]).isdisjoint(new["held"]) and set(old["seeds"]).isdisjoint(new["seeds"])
    assert old["train"]==new["train"]
    assert set(old["train"]).isdisjoint(old["held"]+new["held"])
    a={**cross["rows"],"ordinary":old["rows"]["ordinary"],"obs_current":old["rows"]["current"]}
    res={}
    for label,stem,held in (("initial_oracle","",old["held"]),("confirmation_oracle","independent-",new["held"])):
        record=load(stem,task)
        assert record["ids"]==held
        oracle={k:[{"observed":v}] for k,v in record["scores"].items()}
        res[label]={ref:{field:paired(oracle,"rgb_current",ref,"observed",field)
                         for field in ("correct","regret")} for ref in ("cls","rgb_local","rgb_scrambled","rgb_smooth")}
    for tag,rows in (("initial",a),("confirmation",new["rows"])):
        v={}
        for m,ref in (("current","ordinary"),("current","self"),("current","smooth"),("current","obs_current"),
                      ("obs_current","ordinary")):
            v[f"{m}-{ref}"]={f"{e}_{f}":paired(rows,m,ref,e,f) for e in ("roll","observed") for f in ("regret","correct")}
        res[tag]=v
    joint=load("joint-",task)
    assert joint["first_ids"]==old["held"] and joint["held"]==new["held"]
    assert set(joint["seeds"]).isdisjoint(old["seeds"]+new["seeds"])
    assert joint["train"]==new["train"]
    for panel in ("initial","independent"):
        rows={k:[v[panel] for v in vs] for k,vs in joint["rows"].items()}
        res[f"joint_{panel}"]={ref:{f"{e}_{f}":paired(rows,"joint_current",ref,e,f)
                                    for e in ("roll","observed") for f in ("correct","regret")}
                              for ref in ("ordinary","current","joint_self","joint_smooth")}
    res["amplitude"]={k:float(np.mean([np.mean(r["motion"]["log_absolute"]) for r in runs]))
                      for k,runs in joint["rows"].items()}
    return res


if __name__=="__main__":
    scores={t:summary(t) for t in ("reacher","pusht","cube","tworooms")}
    (ROOT/"spatial-current-summary.json").write_text(json.dumps(scores,indent=2,allow_nan=False))
