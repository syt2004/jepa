"""Measure whether a mined action actually moves a held-out simulator away from a reached goal."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from method_pilot import HERE,ROOT,model_for
from physics import environment
from task_units import error_units,native


def generate(task,backtrack=False):
    with np.load(HERE/f"choice-branches-{task}.npz") as f:
        h,target,pre,real=(torch.from_numpy(f[k]) for k in ("pre","end","prefix","branches"))
        ids=f["ids"].tolist()
    target=target[:,0]
    real=real[:,0]
    model=model_for(task,real.shape[-1]//5).eval().requires_grad_(False)
    prior=model.action_encoder(pre)
    mid=model.predict(h[:,:2],prior)[:,-1]
    histories=torch.stack([h,torch.cat([h[:,:2],mid[:,None]],1)],0)
    def cost(actions):
        raw=actions.unsqueeze(1)
        ac=torch.cat([prior.repeat(2,1,1),model.action_encoder(raw)],1)
        out=model.predict(histories.flatten(0,1),ac)[:,-1]
        return (out-target.repeat(2,1)).square().mean(1).reshape(2,len(h))
    x=real.repeat(2,1).requires_grad_()
    c0=cost(x)
    g,=torch.autograd.grad(c0.sum(),x)
    clean,imag=F.normalize(g,dim=1,eps=1e-15).chunk(2)
    unit=F.normalize(clean-imag,dim=1,eps=1e-12)
    random=F.normalize(torch.randn(unit.shape,generator=torch.Generator().manual_seed(492331)),dim=1)
    directions={"opposed":unit,"steepest":-imag,"random":random,"mispaired":unit.roll(1,0)}
    with np.load(HERE/f"fresh-{task}.npz") as f:
        pack=dict(f)
    bank=[]
    for part in ("prospective","timing","replication"):
        with np.load(ROOT/part/task/"observations.npz") as d:
            bank.append(torch.from_numpy(((d["actions"]-d["mean"])/d["sd"]).astype("float32")).reshape(-1,real.shape[-1]))
    bank=torch.cat(bank)
    lo,hi=bank.amin(0),bank.amax(0)
    results={}
    with torch.no_grad():
        for k,direction in directions.items():
            a=real.clone()
            accepted=torch.zeros(len(real),dtype=torch.bool)
            used=torch.zeros(len(real))
            for radius in ((.25,.0625,.015625,.00390625,.0009765625) if backtrack else (.25,)):
                candidate=(real+radius*np.sqrt(real.shape[-1])*direction).clamp(lo,hi)
                change=cost(candidate.repeat(2,1))-c0.detach()
                keep=(~accepted)&(change[1]<0)&(change[0]>0) if backtrack else torch.ones_like(accepted)
                a[keep]=candidate[keep]
                used[keep]=radius
                accepted|=keep
            delta=cost(a.repeat(2,1))-c0.detach()
            results[k]={"action":a.numpy(),"student_prefers_alt":(delta[1]<0).tolist(),
                        "teacher_prefers_logged":(delta[0]>0).tolist(),"radius":used.tolist()}
    return pack,ids,results


def run(task,backtrack=False):
    p,ids,rows=generate(task,backtrack)
    commands=p["actions"].reshape(len(ids),5,5,-1)
    env,push=environment(task)
    def execute(i,last):
        if task=="pusht":
            s=p["state"][2*i].copy()
            push.configure(env,911+i,s,s[-2:])
        elif task=="tworooms":
            env.reset(seed=911+i)
            env._set_state(p["proprio"][2*i].copy())
            env._set_goal_state(p["proprio"][2*i+1].copy())
        else:
            env.reset(seed=911+i)
            env.set_state(p["qpos"][2*i].copy(),p["qvel"][2*i].copy())
            if task=="cube":
                pose=p["qpos"][2*i+1]
                joint=int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
                env.set_target_pos(0,pose[joint:joint+3],pose[joint+3:joint+7])
            else:
                env.env.task.target_qpos=None
        for segment in (*commands[i,:2],last):
            for a in segment:
                obs,*_=env.step(a.astype(np.float64))
        if task=="reacher":
            return env.info["qpos"].copy()
        if task=="cube":
            return env._data.joint("object_joint_0").qpos[:3].copy()
        if task=="pusht":
            return native(task,obs["state"]).copy()
        return env.agent_position.numpy().copy()
    try:
        original=[execute(i,a[2]) for i,a in enumerate(commands)]
        for record in rows.values():
            normalized=record.pop("action").reshape(len(ids),5,-1)
            act=normalized*p["sd"]+p["mean"]
            alt=np.stack([execute(i,last) if record["radius"][i]>0 else original[i] for i,last in enumerate(act)])
            record["physical_displacement"]=error_units(task,alt,np.stack(original),local=True).tolist()
    finally:
        env.close()
    name="choice-backtrack" if backtrack else "choice-challenge"
    (HERE/f"{name}-{task}.json").write_text(json.dumps({"ids":ids,"arms":rows},allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1],"--backtrack" in sys.argv)
