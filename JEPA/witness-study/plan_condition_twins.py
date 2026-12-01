"""Hold the planner input fixed and change only admissible initial velocities."""
import hashlib
import json
import sys

import numpy as np

from first_hit import reset,trace
from gradient_conflict import first
from physics import environment
from plan_condition import BASE,DEST,SEEDS,TASK,cases,load


def locations(batch):
    if batch=="new":
        return DEST,BASE
    folder=DEST/batch
    folder.mkdir(exist_ok=True)
    return folder,BASE.parent/batch


def screen(batch="new"):
    dest,source=locations(batch)
    _,pack,pairs,actions=cases(TASK,source)
    low,high=np.quantile(np.load(BASE/"prior.npz")["state"][:,2:],[.01,.99],axis=0)
    env,push=environment(TASK)
    direction=np.arange(8)*np.pi/4
    unit=np.column_stack((np.cos(direction),np.sin(direction)))
    records=[]
    for i,r in enumerate(pairs):
        q=r["q"]
        if batch!="new" and r["episode"] in np.load(BASE/"prior.npz")["episodes"]:
            continue
        original=pack["qvel"][2*q]
        state={**pack,"qvel":pack["qvel"].copy()}
        reset(TASK,env,push,pack,q,True)
        image=env.render().copy()
        rows=[]
        eligible=0
        for radius in (0.,.25,.5,1.,2.):
            for v in (original+radius*(unit[:1] if radius==0 else unit)):
                if radius and not np.all((low<=v)&(v<=high)):
                    continue
                eligible+=1
                state["qvel"][2*q]=v
                for a in actions[i]:
                    s=trace(TASK,env,push,state,q,a)
                    if not (s["terminal"] and s["first"]):
                        break
                else:
                    reset(TASK,env,push,state,q,True)
                    assert np.array_equal(image,env.render())
                    rows.append(dict(radius=radius,v=v.tolist()))
        assert rows and rows[0]["radius"]==0 and np.array_equal(rows[0]["v"],original)
        records.append(dict(q=q,episode=r["episode"],tested=eligible,valid=rows,
                            far=int(np.argmax([v["radius"] for v in rows])),
                            image_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
    blob=json.dumps(records,allow_nan=False).encode()
    (dest/"equivalent-inputs.json").write_bytes(blob)
    (dest/"equivalent-inputs.sha256").write_text(hashlib.sha256(blob).hexdigest())
    print("queries",len(records),"valid worlds",sum(len(r["valid"]) for r in records),flush=True)


def evaluate(batch="new"):
    dest,source=locations(batch)
    path=dest/"equivalent-inputs.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==(dest/"equivalent-inputs.sha256").read_text()
    records=load(path)
    original,pack,pairs,_=cases(TASK,source)
    env,push=environment(TASK)
    seeds={"new":SEEDS,"equal-source":(423761,807371),"mean-edit":(932307,569219)}[batch]
    opts=[[np.load(original/arm/f"seed-{s}-actions.npy") for arm in ("a","b")] for s in seeds]
    if batch=="new":
        ground=[load(dest/arm/"replay.json") for arm in ("a","b")]
    else:
        ground=load(BASE.parent/"first-hit"/TASK/f"paths-{batch}.json")
    lookup={p["q"]:i for i,p in enumerate(pairs)}
    out=[]
    for r in records:
        q=r["q"]
        i=lookup[q]
        p=pairs[i]
        assert (q,r["episode"])==(p["q"],p["episode"])
        state={**pack,"qvel":pack["qvel"].copy()}
        hits=[]
        for alt in r["valid"]:
            state["qvel"][2*q]=alt["v"]
            hits.append([[first(TASK,env,push,state,q,arms[j][i]) for j in range(2)] for arms in opts])
        if batch=="new":
            expected=[[g[i]["after"][s]["first"] for g in ground] for s in range(2)]
        else:
            expected=[[a["first"] for a in arms] for arms in ground[i]["after"]]
        assert hits[0]==expected
        out.append(dict(q=q,episode=r["episode"],first=hits))
    (dest/"equivalent-outcomes.json").write_text(json.dumps(out,allow_nan=False))
    summarize(records,out,BASE if batch=="new" else dest,seeds)


def summarize(records,out,dest,seeds):
    stats=dict(n=len(out),worlds=0,with_alternative=0,far_arm_flips=0,far_winner_flips=0,
               far_unique_queries=0,any_arm_ambiguous=0,any_winner_ambiguous=0,
               any_queries=0,repeat_same_pair=0,repeat_fixed_winners=0,seed_query_cases=[0,0])
    example=None
    for r,y in zip(records,out,strict=True):
        hits=np.array(y["first"])>0
        delta=hits[:,:,0].astype(int)-hits[:,:,1].astype(int)
        stats["worlds"]+=len(hits)
        stats["with_alternative"]+=int(len(hits)>1)
        far=r["far"]
        stats["far_arm_flips"]+=int((hits[0]!=hits[far]).sum())
        cross=(delta[0]*delta[far])<0
        stats["far_winner_flips"]+=int(cross.sum())
        stats["far_unique_queries"]+=int(cross.any())
        stats["any_arm_ambiguous"]+=int((hits.any(0)!=hits.all(0)).sum())
        ambiguous=(delta.min(0)*delta.max(0))<0
        stats["any_winner_ambiguous"]+=int(ambiguous.sum())
        stats["any_queries"]+=int(ambiguous.any())
        for j in range(2):
            stats["seed_query_cases"][j]+=int(ambiguous[j])
        reversal=delta[:,None]*delta[None,:]<0
        stable=reversal.all(2)
        stats["repeat_same_pair"]+=int(stable.any())
        stats["repeat_fixed_winners"]+=int((stable&(delta[:,0]==delta[:,1])[:,None]).any())
        if example is None and ambiguous.any():
            s=int(np.flatnonzero(ambiguous)[0])
            w=[int(np.flatnonzero(delta[:,s]==sign)[0]) for sign in (1,-1)]
            example=dict(q=r["q"],episode=r["episode"],seed=seeds[s]+r["q"],
                         worlds=[r["valid"][j] for j in w],first=[y["first"][j][s] for j in w],
                         hash=r["image_sha256"])
    stats["example"]=example
    (dest/"equivalent-results.json").write_text(json.dumps(stats,indent=2,allow_nan=False))
    print(stats)


if __name__=="__main__":
    {"screen":screen,"evaluate":evaluate}[sys.argv[1]](*sys.argv[2:])
