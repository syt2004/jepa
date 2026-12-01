"""Compare single-log center training and its oracle at the same horizon in four tasks."""
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

from fork_switch_fit import rollout
from menu_center import disjoint
from method_pilot import HERE, ROOT, SEEDS, model_for, panel
from physics import environment
from progress_replay import replay
from single_center import regression
from task_units import FIELD, error_units, native
from transition_plans import plans
from witness_switch import pair_metrics


def forecast(model, start, actions):
    features, endpoints = [], []
    for z, u in zip(start.split(12), actions.split(12)):
        f, p = rollout(model, z[:, None].expand(-1, u.shape[1], -1), u)
        features.append(f)
        endpoints.append(p)
    return torch.cat(features), torch.cat(endpoints)


def encode(model, frames, offset):
    frames = np.stack(frames)
    if offset is not None:
        frames = np.clip(frames.astype(np.int16) + offset, 0, 255).astype(np.uint8)
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255
    if x.shape[-2:] != (224, 224):
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False, antialias=True)
    x = (x - x.new_tensor([.485,.456,.406])[None,:,None,None]) / x.new_tensor([.229,.224,.225])[None,:,None,None]
    return model.encode({"pixels": x[:,None]})["emb"][:,0]


@torch.inference_mode()
def run(task):
    pack, indices, groups, alternatives = plans(task)
    groups = np.asarray(groups)
    model = model_for(task, alternatives.shape[-1]).eval()
    records = [panel(task, ROOT / s / task / "observations.npz") for s in ("prospective","timing","replication")]
    z, u = (torch.cat([r[i] for r in records]) for i in (0,1))
    train_ids = np.concatenate([r[2] for r in records])
    assert len(set(train_ids)) == len(train_ids)
    keep = ~np.isin(groups, train_ids)
    offset = None
    if task == "reacher":
        with np.load(HERE / "reacher-appearance-field.npz") as field:
            keep &= ~np.isin(groups, field["fit"])
            offset = field["offset"]
    old = json.loads((HERE / f"transition-physics-{task}.json").read_bytes())
    np.testing.assert_array_equal(old["groups"], groups)
    expected = np.array(old["error"])[keep]
    indices, groups, alternatives = indices[keep], groups[keep], alternatives[keep]
    assert len(groups) > 0
    env, push = environment(task)
    outcomes, physical, render_error = [], [], []
    try:
        for row, q in enumerate(indices):
            states, frames = [], []
            # Include a factual replay to measure the replay-image domain gap.
            for plan in [*alternatives[row], pack["actions"][q]]:
                state = replay(task, env, push, pack, int(q), plan).copy()
                if task == "reacher":
                    env.env.task.target_qpos = None
                states.append(state)
                frames.append(env.render().copy())
            states = np.stack(states[:-1])
            goal = native(task, pack[FIELD[task]][2*q+1])
            np.testing.assert_allclose(error_units(task, states, goal), expected[row], atol=1e-5, rtol=1e-5)
            observed = encode(model, frames, offset)
            render_error.append(float((observed[-1]-torch.from_numpy(pack["goal"][q])).square().mean()))
            outcomes.append(observed[:-1])
            physical.append(error_units(task, states[:,None], states[None], local=True))
    finally:
        env.close()
    end, distance = torch.stack(outcomes).double(), np.stack(physical)
    commands = torch.tensor((alternatives-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(len(indices),6,5,-1)
    starts = torch.from_numpy(pack["start"][indices]).reshape(len(indices),-1)
    f, p = forecast(model, starts, commands)
    p = p.double()
    def parts(origin, act, feat):
        return [origin[:,None].expand(-1,act.shape[1],-1),act.flatten(2),feat]
    def measure(q):
        cost=(q[:,:,None]-end[:,None]).square().mean(-1)
        return pair_metrics(cost.numpy(),distance)
    out = {"ids":groups.tolist(), "factual_render_mse":render_error, "oracle":disjoint(p,end,distance),
           "images":measure(end),"native":measure(p),"splits":{}}
    for seed in SEEDS:
        order=np.random.default_rng(seed).permutation(len(z))
        tr,cal=order[:80],order[80:]
        # The factual action and five nearby trajectories supply actions only.
        # Build train/cal menus separately. Logging propensities here are unknown.
        bank=torch.empty((len(z),6),dtype=torch.long)
        for sel in (tr,cal):
            d=torch.cdist(z[sel,0],z[sel,0])
            d.fill_diagonal_(torch.inf)
            bank[sel,0]=torch.tensor(sel)
            bank[sel,1:]=torch.tensor(sel)[d.topk(5,largest=False).indices]
        train_u=u[bank]
        tf,tp=forecast(model,z[:,0],train_u)
        xparts=parts(z[:,0],train_u,tf)
        testparts=parts(starts,commands,f)
        design, test = [], []
        for a,b in zip(xparts,testparts):
            ref=a[tr].flatten(0,1)
            scale=ref.std(0).clamp_min(1e-5)*ref.shape[-1]**.5
            design.append((a-ref.mean(0))/scale)
            test.append((b-ref.mean(0))/scale)
        design,test=torch.cat(design,-1).double(),torch.cat(test,-1).double()
        error=(z[:,-1]-tp[:,0]).double()
        arms={}
        for arm, ref in (("single",tp[:,0]),("raw",tp.mean(1)),("wrong",tp[:,1])):
            shift,=regression(design.mean(1),(z[:,-1]-ref).double(),tr,cal,error[cal],[test.mean(1)])
            arms[arm]=measure(p+shift[:,None])
        indiv,=regression(design[:,0],error,tr,cal,error[cal],[test])
        arms["ordinary"]=measure(p+indiv)
        arms["average_ordinary"]=measure(p+indiv.mean(1,keepdim=True))
        out["splits"][str(seed)]={"train":train_ids[tr].tolist(),"arms":arms}
    (HERE/f"long-menu-center-{task}.json").write_text(json.dumps(out,allow_nan=False))
    print(task,len(groups),sum(out["oracle"]["trials"]),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        run(name)
