"""Complete the two missing paired seed schedules and verify their physical outcomes."""
import hashlib
import json
import sys

import numpy as np

from block_pair import ARMS
from cem import main as optimize
from physics import environment
from progress_replay import replay
from task_units import HERE, FIELD, error_units, load, native

ROOT=HERE/"factual-support"
SECOND=181964
THIRD=742191


def search(task,seed):
    for arm in ARMS:
        if seed==SECOND and arm=="original":
            continue
        folder=ROOT/task/arm
        result=folder/f"seed-{seed}.json"
        actions=folder/f"seed-{seed}-actions.npy"
        if result.exists() and actions.exists():
            assert len(json.loads(result.read_text()))==len(np.load(actions))==len(load(folder)["eps"])
            continue
        optimize(task,prospective=True,pair_arm=arm,pair_repeat_seed=seed)


def evaluate(task,seed):
    folder=ROOT/task
    data=load(folder)
    eligible=[r for r in json.loads((folder/"pair-eligibility.json").read_text()) if r["accepted"]]
    env,push=environment(task)
    result=[]
    for arm in ARMS:
        src=folder/arm
        content=(src/"scores.json").read_bytes()
        assert hashlib.sha256(content).hexdigest()==(src/"frozen-sha256.txt").read_text()==(src/"prediction-sha256.txt").read_text()
        inputs=json.loads(content)
        obs=load(src)
        fresh=not(seed==SECOND and arm=="original")
        raw=np.load(src/f"seed-{seed}-actions.npy" if fresh else folder/"cem-actions.npy")
        prior=json.loads((folder/"factual-support-progress.json").read_text()) if not fresh else None
        rows=[]
        for ix,(p,r) in enumerate(zip(inputs,eligible,strict=True)):
            q=p["q"]
            assert q==r["q"] and p["episode"]==data["eps"][q]==obs["eps"][ix]
            goal=native(task,data[FIELD[task]][2*q+1])
            endpoint=replay(task,env,push,data,q,raw[ix if fresh else q])
            distance=float(error_units(task,endpoint,goal))
            ok=bool(env.eval_state(goal,endpoint)[0]) if task=="pusht" else bool(distance<=1 if task=="cube" else distance<1)
            if prior is not None:
                assert ok!=prior[q]["failed"]
                np.testing.assert_allclose(distance,prior[q]["errors"][1])
            rows.append(dict(q=q,episode=p["episode"],seed=seed+q,success=ok,error=distance))
        result.append(rows)
    records=[dict(original=a,reversed=b) for a,b in zip(*result,strict=True)]
    target=folder/f"pair-seed-{seed}.json"
    target.write_text(json.dumps(records,indent=2))
    print(task,seed,len(records),sum(r["original"]["success"]!=r["reversed"]["success"] for r in records),flush=True)


if __name__=="__main__":
    task,mode,seed=sys.argv[1:]
    {"search":search,"evaluate":evaluate}[mode](task,int(seed))
