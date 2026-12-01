import hashlib
import json
import sys

import numpy as np
import torch

from first_hit import trace
from gradient_conflict import first
from physics import environment
from plan_condition import BASE,DEST,SEEDS,TASK,bank,cases,infer,load,risk


def write(path,rows):
    path.write_text(json.dumps(rows,allow_nan=False))


def verified(path,checksum):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==checksum.read_text()
    return load(path)


def controls():
    folder,pack,pairs,actions=cases(TASK,BASE)
    eps,_,_,edits,_=bank()
    mapping={ep:i for i,ep in enumerate(eps)}
    observer=verified(folder/"observer.json",folder/"observer.sha256")
    env,push=environment(TASK)
    result=[]
    for i,(r,o) in enumerate(zip(pairs,observer,strict=True)):
        q=r["q"]
        assert q==o["q"] and r["episode"]==o["episode"]
        ix=[mapping[ep] for ep in o["donors"]]
        sources={"prior":o["velocity"]["prior"],"both":o["velocity"]["both"],"true":pack["qvel"][2*q]}
        row=dict(q=q,episode=r["episode"])
        for name,v in sources.items():
            state={**pack,"qvel":pack["qvel"].copy()}
            state["qvel"][2*q]=v
            row[name]=[[first(TASK,env,push,state,q,a+e) for e in edits[ix]] for a in actions[i]]
        result.append(row)
    write(folder/"privileged.json",result)
    print(len(result),"paired simulator interventions")


def evaluate(*arms):
    torch.set_num_threads(1)
    folder,pack,pairs,initial=cases(TASK,BASE)
    with (BASE/"transition.pt").open("rb") as f:
        net=torch.jit.load(f)
    prior=np.load(BASE/"prior.npz")["state"]
    observer=verified(folder/"observer.json",folder/"observer.sha256")
    env,push=environment(TASK)
    for arm in arms or ("a","b","natural"):
        assert arm in ("a","b","natural")
        records=[]
        p=folder/arm
        scores=verified(p/"scores.json",p/"frozen-sha256.txt")
        assert (p/"prediction-sha256.txt").read_text()==(p/"frozen-sha256.txt").read_text()
        assert hashlib.sha256((p/"observations.npz").read_bytes()).hexdigest()==(p/"inputs-sha256.txt").read_text()
        with np.load(p/"observations.npz") as z:
            originals=z["actions"]
            np.testing.assert_equal(z["eps"],[s["episode"] for s in scores])
        optimized=[np.load(p/f"seed-{s}-actions.npy") for s in SEEDS]
        tables=[load(p/f"seed-{s}.json") for s in SEEDS]
        assert all(len(a)==len(scores) for a in (*optimized,*tables))
        for i,s in enumerate(scores):
            q=s["q"]
            orig=trace(TASK,env,push,pack,q,originals[i])
            assert orig["terminal"] and orig["first"]>0
            row=dict(q=q,episode=s["episode"],original=orig,after=[],post=[])
            if arm!="natural":
                o=observer[i]
                assert o["q"]==q and o["episode"]==s["episode"]
                goal=np.array(o["goal"])
                x,w=infer(net,prior,o["pose"],goal,initial[i])
                np.testing.assert_allclose(w["both"]@x[:,2:],o["velocity"]["both"])
                state=np.r_[pack["qpos"][2*q],pack["qvel"][2*q]][None]
            for actions,table in zip(optimized,tables,strict=True):
                assert table[i]["q"]==i and np.isfinite([table[i]["start"],table[i]["final"]]).all()
                a=actions[i]
                row["after"].append(trace(TASK,env,push,pack,q,a))
                if arm!="natural":
                    r=risk(net,x,a[None],goal)
                    row["post"].append(dict(both=float(w["both"]@r),prior=float(w["prior"]@r),
                                        true=float(risk(net,state,a[None],pack["qpos"][2*q+1])[0])))
            records.append(row)
        write(p/"replay.json",records)
        print(arm,len(records),"two physical seed replays",flush=True)


if __name__=="__main__":
    {"controls":controls,"evaluate":evaluate}[sys.argv[1]](*sys.argv[2:])
