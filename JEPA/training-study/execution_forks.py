"""Original simulators, natural 25-control branches, and outcome/forecast separation."""
import argparse
import numpy as np
import torch
from method_pilot import HERE,ROOT,model_for
from physics import environment
from task_units import native,FIELD
from cube_prefix_swap import encode


def queries(task,mode):
    if mode in ("search-a","search-b"):
        source=ROOT/("factual-support" if mode=="search-a" else "prospective")/task
        with np.load(source/"observations.npz") as f:
            d=dict(f)
        actions=np.stack((d["actions"],np.load(source/"cem-actions.npy")),axis=1)
        return d,actions,np.repeat(d["eps"][:,None],2,axis=1)
    with np.load(ROOT/task/"observations.npz") as f:
        d=dict(f)
    if mode=="paired":
        from cube_expert_audit import load_fields
        import json
        pairs=json.loads((HERE/"cube-expert-nearby-all.json").read_text())["independent_pairs"]
        ids=np.array([i for p in pairs for i in p["episodes"]])
        rows=np.array([i for p in pairs for i in p["rows"]])
        starts,_,v=load_fields(512,1024,["qpos","qvel","action"])
        idx=rows-starts[0]
        with np.load(HERE/"cube-expert-nearby-features.npz") as f:
            np.testing.assert_array_equal(ids,f["ids"])
            d.update(eps=ids,goal=f["z"][:,1],start=f["z"][:,0],idx=rows)
        for k in ("qpos","qvel"):
            d[k]=v[k][idx[:,None]+[0,25]].reshape(2*len(ids),-1)
        actions=v["action"][idx[:,None]+np.arange(25)]
        d["actions"]=actions
        menu=np.stack([np.arange(len(ids)),np.arange(len(ids))^1],1)
        return d,actions[menu],ids[menu]
    with np.load(ROOT/"prospective"/task/"observations.npz") as f:
        donors,ids=f["actions"],f["eps"]
    rng=np.random.default_rng(612035)
    menus=[];sources=[]
    for i,a in enumerate(d["actions"]):
        ok=(ids//101!=d["eps"][i]//101) if task=="pusht" else ids!=d["eps"][i]
        allowed=np.flatnonzero(ok)
        dist=(((donors[allowed]-a)/d["sd"])**2).mean((1,2))
        near=allowed[np.argsort(dist,kind="stable")[:6]]
        others=rng.choice(np.setdiff1d(allowed,near),6,replace=False)
        sel=np.r_[near,others]
        menus.append(np.concatenate((a[None],donors[sel])))
        sources.append(np.r_[d["eps"][i],ids[sel]])
    return d,np.array(menus),np.array(sources)


def reset(task,env,push,d,i,seed):
    s,g=d[FIELD[task]][2*i:2*i+2]
    if task=="pusht":
        push.configure(env,seed,s,None)
        env._set_goal_state(g)
    else:
        env.reset(seed=seed)
        if task=="tworooms":
            env._set_state(s);env._set_goal_state(g)
        else:
            env.set_state(s,d["qvel"][2*i])
            if task=="cube":env.set_target_pos(0,g[-7:-4],g[-4:])
            # Prevent dm_control's automatic post-terminal reset while recording
            # the full path. Apply the task's success predicate at every tick.
            else:env.env.task.target_qpos=None
    return np.asarray(env.render()).copy()


def state(task,env,obs):
    if task=="cube":return env._data.joint("object_joint_0").qpos[:3].copy()
    if task=="reacher":return env.info["qpos"].copy()
    if task=="tworooms":return env.agent_position.numpy().copy()
    return obs["state"].copy()


@torch.inference_mode()
def run(task,mode,begin,end):
    d,menus,donors=queries(task,mode)
    model=model_for(task,menus.shape[-1]).eval()
    env,push=environment(task)
    gathered={k:[] for k in ("sim_z","sim_start","physical","controls","goal_state","start_state","episode","source","goal","archive_start")}
    try:
        for i in range(begin,min(end,len(menus))):
            frames=[];paths=[]
            for j,plan in enumerate(menus[i]):
                start=reset(task,env,push,d,i,(911 if mode.startswith("search") else 34209)+i)
                if j==0: first=start
                else: np.testing.assert_array_equal(first,start)
                path=[]
                for k,a in enumerate(plan,1):
                    obs,*_=env.step(a.astype(float))
                    path.append(state(task,env,obs))
                    if k%5==0: frames.append(np.asarray(env.render()).copy())
                paths.append(path)
            z=torch.cat([encode(model,frames[j:j+16]) for j in range(0,len(frames),16)])
            values=dict(sim_z=z.reshape(len(menus[i]),5,-1).numpy(),sim_start=encode(model,[first])[0].numpy(),
                physical=np.array(paths),controls=((menus[i]-d["mean"])/d["sd"]).astype(np.float32),
                goal_state=d[FIELD[task]][2*i+1],start_state=d[FIELD[task]][2*i],episode=d["eps"][i],
                source=donors[i],goal=d["goal"][i],archive_start=d["start"][i])
            for k,v in values.items():gathered[k].append(v)
    finally:env.close()
    np.savez_compressed(HERE/f"execution-forks-{task}-{mode}-{begin}-{end}.npz",**gathered)
    print(task,mode,begin,end,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task");p.add_argument("mode");p.add_argument("begin",type=int);p.add_argument("end",type=int)
    a=p.parse_args();torch.set_num_threads(2);run(a.task,a.mode,a.begin,a.end)
