"""Fixed confirmation set for Cube, with new original episodes and a new six-action menu."""
import json
import numpy as np
import torch
from choice_branches import build
from choice_pixels import images
from data import read
from method_pilot import HERE,ROOT,model_for
from postponed_pair import run


def check_physics():
    from physics import environment
    with np.load(HERE/"segment-validation-source-cube.npz") as src:
        ids,u,pos,vel=[src[k] for k in ("eps","actions","qpos","qvel")]
    env,_=environment("cube")
    deviations=[]
    try:
        for j,actions in enumerate(u):
            env.reset(seed=911+j)
            env.set_state(pos[2*j].copy(),vel[2*j].copy())
            adr=int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
            target=pos[2*j+1]
            env.set_target_pos(0,target[adr:adr+3],target[adr+3:adr+7])
            measured=[]
            for block in actions.reshape(5,5,-1):
                for a in block:
                    env.step(a.astype(np.float64))
                measured.append(env._data.joint("object_joint_0").qpos[:3].copy())
            expected=pos[2*len(ids)+6*j+1:2*len(ids)+6*j+6,adr:adr+3]
            deviations.append(np.linalg.norm(np.stack(measured)-expected,axis=1).tolist())
    finally:
        env.close()
    (HERE/"postponed-confirm-state.json").write_text(json.dumps({"ids":ids.tolist(),"distance":deviations},allow_nan=False))


@torch.no_grad()
def main():
    task="cube"
    source=HERE/"segment-validation-source-cube.npz"
    if not source.exists():
        def select(lengths):
            choices=np.flatnonzero((np.arange(len(lengths))>=1280)&(lengths>=26))
            return np.random.default_rng(819361).choice(choices,48,replace=False)
        raw,a,_,_,ids,idx,states=read(task,episode_selector=select,episode_limit=1536,anchor_frames=True)
        scale=json.loads((ROOT/task/"scale.json").read_bytes())
        model=model_for(task,a.shape[-1]).eval()
        z=torch.cat([model.encode({"pixels":images(v)})["emb"] for v in torch.from_numpy(raw).split(2)])
        np.savez_compressed(source,actions=a,eps=ids,idx=idx,anchors=z.numpy(),mean=scale["mean"],sd=scale["sd"],**states)
    b=HERE/"segment-validation-branches-cube.npz"
    q=HERE/"motion-follow-confirm-cube.npz"
    if not b.exists():
        build(task,confirmation=True)
    if not q.exists():
        build(task,confirmation=True,follow=True)
    with np.load(source) as src,np.load(b) as branch,np.load(q) as post:
        ids=src["eps"]
        np.testing.assert_array_equal(ids,branch["ids"])
        np.testing.assert_array_equal(ids,post["ids"])
        assert len(set(ids))==48 and min(ids)>=1280
        # Compare the logged branch to the actual archive render, at all five timepoints.
        factual=np.concatenate((branch["pre"],branch["end"][:,:1],post["end"][:,:1]),1)
        true=src["anchors"][:,:5]
        gaps=((true-factual)**2).mean(2)
        drift=((true[:,1:]-true[:,:-1])**2).mean(2)
    (HERE/"postponed-confirm-render.json").write_text(json.dumps({
        "ids":ids.tolist(),"frame_mse":gaps.tolist(),"step_mse":drift.tolist()},allow_nan=False))
    run(task,True)
    check_physics()
    from postponed_choice import run as train
    train(task,True)


if __name__=="__main__":
    torch.set_num_threads(2)
    main()
