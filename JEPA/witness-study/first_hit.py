"""Re-score archived open-loop actions with the native first-termination event."""
import hashlib
import json
import sys

import numpy as np
import torch

from center_contrast import cases
from equal_source import ARMS,ROOT,model_for
from equal_source_report import load
from physical_risk import trajectory
from physics import environment
from task_units import FIELD,error_units,native
from unscreened_distillation import gather


OUT=ROOT/"first-hit"
SEEDS={"equal-source":(423761,807371),"mean-edit":(932307,569219)}


@torch.inference_mode()
def predicted_cost(model,h,g,actions,pack):
    z=torch.as_tensor(h,dtype=torch.float32).reshape(len(h),1,-1)
    target=torch.as_tensor(g,dtype=torch.float32).reshape(len(h),1,-1)
    u=torch.as_tensor((actions-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(len(h),5,-1)
    return (trajectory(model,z,u)-target).square().sum(-1).numpy()


def forecast_scores(task):
    torch.set_num_threads(1)
    meta=load(ROOT/"physical-risk"/f"teacher-{task}.json")
    bank=gather(task,meta)
    model=model_for(task,bank["actions"].shape[-1])
    p=OUT/task
    p.mkdir(exist_ok=True)
    assert not list(p.glob("paths-*.json"))
    with np.load(ROOT/"prospective"/task/"observations.npz") as ref:
        temp=float(np.median(predicted_cost(model,bank["h"],bank["g"],bank["actions"],ref)[:,-1]))
    assert temp>0
    result={}
    for batch in SEEDS:
        _,pack,rows,actions=cases(task,ROOT/batch)
        group=lambda e: np.asarray(e)//101 if task=="pusht" else np.asarray(e)
        assert set(group(pack["eps"])).isdisjoint(group(bank["eps"]))
        ix=[r["q"] for r in rows]
        readings=[predicted_cost(model,pack["start"][ix],pack["goal"][ix],actions[:,side],pack) for side in (0,1)]
        raw=np.stack(readings,axis=1)
        result[batch]=[dict(q=r["q"],episode=r["episode"],terminal=vals[:,-1].astype(float).tolist(),
                            opportunity=(-np.exp(-vals.astype(float)/temp).mean(1)).tolist())
                       for r,vals in zip(rows,raw,strict=True)]
    blob=json.dumps(dict(temperature=temp,scores=result),allow_nan=False).encode()
    (p/"forecast.json").write_bytes(blob)
    (p/"forecast.sha256").write_text(hashlib.sha256(blob).hexdigest())


def reset(task,env,push,pack,q,stop):
    s,g=pack[FIELD[task]][2*q:2*q+2]
    if task=="pusht":
        push.configure(env,911+q,s,None)
        env._set_goal_state(g.copy())
    else:
        env.reset(seed=911+q)
        if task=="tworooms":
            env._set_state(s)
            env._set_goal_state(g)
        else:
            env.set_state(s,pack["qvel"][2*q])
            if task=="reacher":
                if stop:
                    env.set_target_qpos(g.copy())
                else:
                    env.env.task.target_qpos=None
            else:
                env.set_target_pos(0,g[-7:-4],g[-4:])
    return native(task,s),native(task,g)


def trace(task,env,push,pack,q,actions,error=None,failed=None):
    # Reacher resets on a post-terminal step. Follow the target-free dynamics
    # to reproduce the archived endpoint; repeat with the real target until done.
    start,goal=reset(task,env,push,pack,q,False)
    def hit(state):
        if task=="pusht":
            return bool(env.eval_state(goal,state)[0])
        e=error_units(task,state,goal)
        return bool(e<=1 if task=="cube" else e<1)
    flags=[]
    native_first=0
    for j,u in enumerate(actions,1):
        obs,_,term,trunc,_=env.step(u.astype(np.float64) if task=="pusht" else u)
        assert not trunc
        if task=="pusht":
            state=native(task,obs["state"])
        elif task=="cube":
            state=env._data.joint("object_joint_0").qpos[:3]
        elif task=="tworooms":
            state=env.agent_position.numpy()
        else:
            state=env.info["qpos"]
        flags.append(hit(state))
        if term and not native_first:
            native_first=j
    assert len(flags)==25 and (error is None)==(failed is None)
    if error is not None:
        np.testing.assert_allclose(error_units(task,state,goal),error,atol=1e-7,rtol=1e-6)
        assert (not flags[-1])==failed
    if task=="reacher":
        assert native_first==0
        reset(task,env,push,pack,q,True)
        for j,u in enumerate(actions,1):
            _,_,term,trunc,_=env.step(u)
            assert not trunc
            if term:
                native_first=j
                break
    geometric_first=flags.index(True)+1 if any(flags) else 0
    return dict(initial=hit(start),first=native_first,geometric_first=geometric_first,
                terminal=flags[-1],inside=sum(flags),block_inside=sum(flags[4::5]))


def run(task):
    p=OUT/task
    forecast_scores(task)
    env,push=environment(task)
    for batch,seeds in SEEDS.items():
        folder,pack,rows,actions=cases(task,ROOT/batch)
        tables=[load(folder/f"physical-{s}.json") for s in seeds]
        plans=[[np.load(folder/arm/f"seed-{s}-actions.npy") for arm in ARMS] for s in seeds]
        records=[]
        for i,row in enumerate(rows):
            q=row["q"]
            before=[trace(task,env,push,pack,q,a,e,False) for a,e in zip(actions[i],row["initial_error"],strict=True)]
            after=[]
            for k,table in enumerate(tables):
                sides=[]
                for j,arm in enumerate(ARMS):
                    old=table[arm][i]
                    assert (old["q"],old["episode"])==(q,row["episode"])
                    sides.append(trace(task,env,push,pack,q,plans[k][j][i],old["error"],old["failed"]))
                after.append(sides)
            records.append(dict(q=q,episode=row["episode"],margin=row["initial_error"],before=before,after=after))
        (p/f"paths-{batch}.json").write_text(json.dumps(records,allow_nan=False))
        print(task,batch,len(records),flush=True)
    f=ROOT/"factual-support"/task
    with np.load(f/"observations.npz") as z:
        pack=dict(z)
    records=[]
    for q,(old,a) in enumerate(zip(load(f/"factual-support-progress.json"),np.load(f/"cem-actions.npy"),strict=True)):
        assert q==old["q"] and old["logged"]
        original=trace(task,env,push,pack,q,pack["actions"][q],old["errors"][0],False)
        searched=trace(task,env,push,pack,q,a,old["errors"][1],old["failed"])
        records.append(dict(q=q,episode=int(pack["eps"][q]),before=original,after=searched))
    (p/"paths-natural.json").write_text(json.dumps(records,allow_nan=False))
    print(task,"natural",len(records),flush=True)


if __name__=="__main__":
    run(sys.argv[1])
