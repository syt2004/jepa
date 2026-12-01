"""Test actual AB versus BA choices for a later, independently timed goal in the same scene."""
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F
from method_pilot import HERE,ROOT,model_for
from useful_residual import panels_for
from physics import environment
from task_units import native,error_units


@torch.no_grad()
def run(task,tag):
    data=panels_for(task)[tag]
    with np.load(HERE/f"order-{tag}-{task}.npz") as f:
        mid,acts,truth=[torch.from_numpy(f[k]) for k in ("middle","actions","end")]
        separation,ids=f["distance"],f["ids"]
    src=ROOT/task/"observations.npz" if tag=="external" else HERE/f"{'fresh' if tag=='primary' else 'segment-validation-source'}-{task}.npz"
    with np.load(src) as f:
        groups=f["eps"]//101 if task=="pusht" else f["eps"]
        loc=np.array([int(np.flatnonzero(groups==q)[0]) for q in ids])
        u=f["actions"][loc].reshape(len(ids),5,5,-1)
        states={k:f[k][(2*loc[:,None]+np.arange(2)).flatten()] for k in ("qpos","qvel","proprio","state") if k in f}
    m=model_for(task,u.shape[-1]).eval().requires_grad_(False)
    env,push=environment(task)
    goals,distances=[],[]
    def physical(obs):
        if task=="pusht":
            return native(task,obs["state"]).copy()
        if task=="cube":
            return env._data.joint("object_joint_0").qpos[:3].copy()
        if task=="reacher":
            return env.info["qpos"].copy()
        return env.agent_position.numpy().copy()
    try:
        for i in range(len(ids)):
            ends=[]
            for j in (0,1):
                if task=="pusht":
                    st=states["state"][2*i].copy()
                    push.configure(env,911+i,st,st[-2:])
                elif task=="tworooms":
                    env.reset(seed=911+i)
                    env._set_state(states["proprio"][2*i].copy())
                    env._set_goal_state(states["proprio"][2*i+1].copy())
                else:
                    env.reset(seed=911+i)
                    env.set_state(states["qpos"][2*i].copy(),states["qvel"][2*i].copy())
                    if task=="reacher":
                        env.env.task.target_qpos=None
                    else:
                        pos=states["qpos"][2*i+1]
                        adr=int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
                        env.set_target_pos(0,pos[adr:adr+3],pos[adr+3:adr+7])
                for command in u[i,[0,1,2+j,3-j]].reshape(-1,u.shape[-1]):
                    obs,*_=env.step(command.astype(np.float64))
                ends.append(physical(obs))
                if j==0:
                    for command in u[i,4]:
                        obs,*_=env.step(command.astype(np.float64))
                    goal=physical(obs)
                    goals.append(env.render().copy())
            np.testing.assert_allclose(error_units(task,ends[0],ends[1],local=True),separation[i],rtol=1e-6,atol=1e-6)
            distances.append(error_units(task,np.stack(ends),goal,local=True))
    finally:
        env.close()
    def encode(raw):
        z=torch.from_numpy(np.stack(raw)).permute(0,3,1,2).float()/255
        if z.shape[-2:]!=(224,224):
            z=F.interpolate(z,size=(224,224),mode="bilinear",align_corners=False,antialias=True)
        z=(z-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        return torch.cat([m.encode({"pixels":b[:,None]})["emb"][:,0] for b in z.split(8)]).double()
    goal=encode(goals)
    pre=torch.from_numpy(data["pre"])[:,1:]
    prev=torch.from_numpy(data["prefix"])[:,-1:]
    pred={"real":[],"model":[]}
    for j in (0,1):
        first=torch.cat([prev,acts[:,j:j+1]],1)
        last=m.action_encoder(torch.cat([first,acts[:,1-j:2-j]],1))
        p=m.predict(pre,m.action_encoder(first))[:,-1:]
        for name,v in (("real",mid[:,j:j+1]),("model",p)):
            pred[name].append(m.predict(torch.cat([pre,v],1),last)[:,-1].double())
    d=np.array(distances)
    diff=d[:,0]-d[:,1]
    def score(dec):
        sign=np.sign(dec.numpy())
        # Positive dot selects AB, whose cost gap is diff.
        loss=(.5*(1+sign)*diff).clip(0)+(.5*(1-sign)*(-diff)).clip(0)
        return {"choice":sign.tolist(),"regret":loss.tolist(),"hit":((1-sign*np.sign(diff))/2).tolist()}
    rows={}
    for cm in pred:
        center=sum(pred[cm])/2
        for direct in pred:
            disp=pred[direct][0]-pred[direct][1]
            margin=((goal-center)*disp).sum(1)
            info=score(margin)
            for length in pred:
                amplitude=(pred[length][0]-pred[length][1]).norm(dim=1)
                relative=amplitude/disp.norm(dim=1).clamp_min(1e-14)
                active=(amplitude>1e-12)&(disp.norm(dim=1)>1e-12)
                assert torch.equal(margin[active].sign(),(margin*relative)[active].sign())
            rows[cm+"_"+direct]=info
    center=truth.double().mean(1)
    rows["true_endpoints"]=score(((goal-center)*(truth[:,0]-truth[:,1])).sum(1))
    pack={"ids":ids.tolist(),"goal_distance":d.tolist(),"physically_tied":(np.abs(diff)<1e-8).tolist(),"arms":rows}
    (HERE/f"order-decision-{tag}-{task}.json").write_text(json.dumps(pack,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    parts=sys.argv[2:] or list(panels_for(sys.argv[1]))
    for tag in parts:
        run(sys.argv[1],tag)
