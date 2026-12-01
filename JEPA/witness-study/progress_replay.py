"""Check whether CEM erases goal-directed progress more than equal-length edits."""
import json
import sys

import numpy as np

from physics import environment
from task_units import FIELD, HERE, donor_bank, error_units, load, native


def vector(task, endpoint, anchor):
    diff = np.asarray(endpoint, dtype=float) - np.asarray(anchor, dtype=float)
    if task == "reacher":
        return np.arctan2(np.sin(diff), np.cos(diff)) / .05
    if task == "pusht":
        return np.r_[diff[:4]/20, np.arctan2(np.sin(diff[4]), np.cos(diff[4]))/(np.pi/9)]
    return diff / (.04 if task == "cube" else 16)


def replay(task, env, push, data, i, plan):
    s0, s1 = data[FIELD[task]][2*i:2*i+2]
    if task == "pusht":
        push.configure(env, 911+i, s0, None)
        return native(task, push.execute(env,plan)[0])
    env.reset(seed=911+i)
    if task == "tworooms":
        env._set_state(s0)
        env._set_goal_state(s1)
    else:
        env.set_state(s0, data["qvel"][2*i])
        if task == "cube":
            adr = int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
            assert adr == len(s1)-7
            env.set_target_pos(0,s1[adr:adr+3],s1[adr+3:adr+7])
    for a in plan:
        env.step(a)
    if task == "cube":
        return env._data.joint("object_joint_0").qpos[:3].copy()
    if task == "tworooms":
        return env.agent_position.numpy().copy()
    return env.info["qpos"].copy()


def run(task, split):
    folder = HERE/split/task
    store = HERE/"factual-support"/task
    store.mkdir(parents=True,exist_ok=True)
    dest = store/(split+"-progress.json")
    if dest.is_file():
        return
    data = load(folder)
    chosen = np.load(folder/"cem-actions.npy")
    env, push = environment(task)
    bank = donor_bank([HERE/k/task for k in ("prospective","timing")])
    norms = np.linalg.norm((bank/data["sd"]).reshape(len(bank),-1),axis=1)
    rows = []
    for i, a in enumerate(data["actions"]):
        s0,g = native(task, data[FIELD[task]][2*i:2*i+2])
        to_start = vector(task,s0,g)
        heading = to_start/max(np.linalg.norm(to_start),1e-12)
        length = np.linalg.norm((chosen[i]-a)/data["sd"])
        changes = bank*(length/norms)[:,None,None]
        np.testing.assert_allclose(np.linalg.norm((changes/data["sd"]).reshape(len(bank),-1),axis=1),length)
        endpoints = [replay(task,env,push,data,i,plan) for plan in [a,chosen[i],*(a+changes)]]
        errors = [float(error_units(task,s,g)) for s in endpoints]
        def success(s, err):
            if task=="pusht":
                return bool(env.eval_state(g,s)[0])
            return bool(err<=1 if task=="cube" else err<1)
        projected = [float(vector(task,s,g)@heading) for s in endpoints]
        rows.append(dict(q=i,episode=int(data["eps"][i]),logged=success(endpoints[0],errors[0]),
                         failed=not success(endpoints[1],errors[1]),outside=not success(s0,float(error_units(task,s0,g))),
                         native_motion=float(error_units(task,s0,g)),initial=projected[0],
                         own=projected[1],donors=projected[2:],errors=errors,
                         donor_fail=[not success(s,v) for s,v in zip(endpoints[2:],errors[2:],strict=True)]))
    old = folder/"cem-physics.json"
    if old.exists():
        for x,y in zip(rows,json.loads(old.read_text()),strict=True):
            assert x["q"]==y["q"] and x["logged"]==y["logged_success"] and x["failed"]!=y["chosen_success"]
    dest.write_text(json.dumps(rows,indent=2,allow_nan=False))
    print(task,split,len(rows),sum(x["logged"] for x in rows),sum(x["failed"] for x in rows),flush=True)


if __name__=="__main__":
    run(*sys.argv[1:3])
