"""Check whole simulator state, including the robot, on inputs forced outside the box."""
import sys
import numpy as np

from action_bounds import NAT,OUT,dump,rows_for
from first_hit import reset
from physics import environment


def states(task,env,push,pack,q,actions):
    reset(task,env,push,pack,q,False)
    out = []
    for a in actions:
        obs,_,_,trunc,_ = env.step(a.astype(float) if task=="pusht" else a)
        assert not trunc
        if task=="cube":
            state = np.r_[env._data.qpos,env._data.qvel]
        elif task=="reacher":
            state = np.r_[env.env.physics.data.qpos,env.env.physics.data.qvel]
        elif task=="pusht":
            state = np.r_[obs["state"],list(env.block.velocity),env.block.angular_velocity]
        else:
            state = env.agent_position.numpy()
        out.append(np.array(state,copy=True))
    return np.stack(out)


def run(task):
    pack,rows = rows_for(task,NAT)
    env,push = environment(task)
    checks = []
    for r in rows[:12]:
        q = r["q"]
        a = r["raw"][0].astype(float).copy()
        t = np.arange(len(a))
        j = (t+q)%a.shape[1]
        a[t,j] = np.where(a[t,j]>=0,1.4,-1.4)
        b = np.clip(a,-1,1)
        u,v,repeated = [states(task,env,push,pack,q,x) for x in (a,b,b)]
        checks.append(dict(q=q,episode=r["episode"],dimensions=u.shape[1],
                           maximum=float(abs(u-v).max()),repeat_maximum=float(abs(repeated-v).max())))
    dump(OUT/f"{task}-state.json",checks)
    print(task,len(checks),max(r["maximum"] for r in checks),flush=True)


if __name__=="__main__":
    run(sys.argv[1])
