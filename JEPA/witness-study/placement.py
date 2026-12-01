"""Move five native zero controls across the same 20 controls, goal and start."""
import json
import sys

import numpy as np

from physics import HERE, environment


def experiment(task, evaluate=False, replicate=False,cross=False,unshifted=False):
    folder=HERE/("replication" if replicate else "timing")/task
    x=np.load(folder/"observations.npz")
    n=len(x["eps"])
    field={"reacher":"qpos","pusht":"state","tworooms":"proprio","cube":"qpos"}[task]
    recorded=x[field][2*n:2*n+6*n].reshape(n,6,-1)
    env,push=environment(task)
    if task=="cube":
        env.reset(seed=911)
        adr=int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
    def native(goal,state):
        if task=="pusht": return bool(env.eval_state(goal,state)[0])
        if task=="tworooms": return bool(np.linalg.norm(state-goal)<16)
        if task=="reacher": return bool(np.all(np.abs(state-goal)<.05))
        return bool(np.linalg.norm(state-goal)<=.04)
    def replay(q,actions):
        goal=recorded[q,4]
        if task=="pusht":
            push.configure(env,911+q,x["state"][2*q],None)
            get=lambda obs: obs["state"].copy()
        else:
            env.reset(seed=911+q)
            if task=="tworooms":
                env._set_state(x["proprio"][2*q]);env._set_goal_state(goal)
                get=lambda obs: env.agent_position.numpy().copy()
            else:
                env.set_state(x["qpos"][2*q],x["qvel"][2*q])
                if task=="cube":
                    env.set_target_pos(0,goal[adr:adr+3],goal[adr+3:adr+7])
                    goal=goal[adr:adr+3]
                    get=lambda obs: env._data.joint("object_joint_0").qpos[:3].copy()
                else:
                    get=lambda obs: env.info["qpos"].copy()
        base=recorded[q,0,adr:adr+3] if task=="cube" else recorded[q,0]
        frames=[base]
        for i,a in enumerate(actions):
            obs,*_=env.step(a)
            if (i+1)%5==0: frames.append(get(obs))
        return native(goal,frames[-1]),frames
    if evaluate:
        meta=json.loads((folder/"placement-eligibility.json").read_text())
        eligible=[r for r in meta if r["eligible"]]
        arrays={side:np.load(folder/("placement-"+side)/"cem-actions.npy") for side in ("early","late")}
        if unshifted: arrays["late"]=np.load(folder/"placement-late/unshifted-actions.npy")
        result=[]
        for i,row in enumerate(eligible):
            success={side:replay(row["q"],vals[i])[0] for side,vals in arrays.items()}
            item=dict(**row,early_success=success["early"],late_success=success["late"])
            if cross:
                item["late_edit_in_early"]=replay(row["q"],np.roll(arrays["late"][i],-5,axis=0))[0]
                item["early_edit_in_late"]=replay(row["q"],np.roll(arrays["early"][i],5,axis=0))[0]
            result.append(item)
        name="placement-cross.json" if cross else "placement-results.json"
        if unshifted: name="placement-unshifted-results.json"
        (folder/name).write_text(json.dumps(result,indent=2))
        print(task,"matched placement",len(result),sum(r["early_success"] for r in result),sum(r["late_success"] for r in result),flush=True)
        return
    actions=x["actions"][:16,:20]
    zero=np.zeros_like(actions[:,:5])
    plans={"early":np.concatenate((actions,zero),axis=1),"late":np.concatenate((zero,actions),axis=1)}
    rows=[]
    for q in range(16):
        early,first=replay(q,plans["early"][q]);late,second=replay(q,plans["late"][q])
        close=all(native(a,b) for a,b in zip(first[:5],second[1:]))
        rows.append(dict(q=q,early_logged=early,late_logged=late,eligible=early and late,core_close=close))
    (folder/"placement-eligibility.json").write_text(json.dumps(rows,indent=2))
    keep=np.array([r["q"] for r in rows if r["eligible"]],dtype=int)
    for side,values in plans.items():
        dest=folder/("placement-"+side);dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/"observations.npz",actions=values[keep],eps=x["eps"][keep],
                            start=x["start"][keep],goal=x["anchors"][keep,4])
        (dest/"scores.json").write_text(json.dumps([dict(q=int(q),side=side,higher_risk=(side=="late")) for q in keep]))
    print(task,"both eligible",len(keep),"of 16",flush=True)


if __name__=="__main__":
    experiment(sys.argv[1],"--evaluate" in sys.argv,"--replicate" in sys.argv,"--cross" in sys.argv,"--unshifted" in sys.argv)
