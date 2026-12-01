"""Matched native velocity interventions for the same two-step diagnostic on PushT and Cube."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "witness-study"))
from physics import environment
from prospective import model_for


def pair_starts(pose):
    scale = pose.std(0)
    features = (pose - pose.mean(0)) / np.where(scale > 1e-5, scale, 1)
    a, b = np.split(np.random.default_rng(931017).permutation(len(pose)), 2)
    costs = np.linalg.norm(features[a, None] - features[b], axis=-1)
    for _ in range(len(a)):
        i, j = np.unravel_index(costs.argmin(), costs.shape)
        yield int(a[i]), int(b[j])
        costs[i] = np.inf
        costs[:, j] = np.inf


def render(env, push, task, pose, velocity, seed, first, second):
    if task == "pusht":
        # Identical reset, including the settling step performed by the wrapper.
        push.configure(env, seed, pose.copy(), velocity)
    else:
        env.reset(seed=seed)
        env.set_state(pose.copy(), velocity.copy())
        joint = int(env._model.jnt_qposadr[env._model.joint('object_joint_0').id])
        env.set_target_pos(0, pose[joint:joint+3], pose[joint+3:joint+7])
    images = [env.render().copy()]
    for block in (first, second):
        for action in block:
            env.step(action.astype(np.float64))
        images.append(env.render().copy())
    return images


@torch.inference_mode()
def measure(env, push, model, task, pose, velocities, seed, first, seconds, pack):
    images = np.array([[render(env, push, task, pose, v, seed, first, s) for s in seconds] for v in velocities])
    for branch in images:
        for path in branch:
            np.testing.assert_array_equal(path[0], images[0, 0, 0])
        np.testing.assert_array_equal(branch[0, 1], branch[1, 1])
    frames = torch.from_numpy(images.reshape(-1, *images.shape[-3:])).permute(0, 3, 1, 2).float() / 255
    if frames.shape[-2:] != (224, 224):
        frames = nnf.interpolate(frames, size=(224,224), mode="bilinear", align_corners=False, antialias=True)
    frames = (frames - torch.tensor([.485,.456,.406])[None,:,None,None]) / torch.tensor([.229,.224,.225])[None,:,None,None]
    z = model.encode({"pixels":frames[:,None]})["emb"][:,0].reshape(2,2,3,-1)
    controls = (np.array([[first,s] for s in seconds]) - pack["mean"]) / pack["sd"]
    acts = model.action_encoder(torch.tensor(controls,dtype=torch.float32).reshape(2,2,-1))
    def propagate(mid):
        h = torch.stack([z[0,0,0],mid])[None].expand(2,-1,-1)
        return model.predict(h,acts)[:,-1]
    def energy(x):
        return x.double().square().mean().item()
    image_branches = z[:,0,1]
    single = propagate(image_branches.mean(0))
    separate = torch.stack([propagate(b) for b in image_branches]).mean(0)
    target = z[:,:,2].mean(0)
    def effect(x):
        return x[1] - x[0]
    return dict(one=energy(single-target), many=energy(separate-target),
                one_action=energy(effect(single)-effect(target)), many_action=energy(effect(separate)-effect(target)),
                action_effect=energy(effect(target)), spread=energy(image_branches-image_branches.mean(0)),
                image_shape=list(images.shape[-3:]))


def report(rows):
    rng = np.random.default_rng(64291)
    w = np.ones((4001,len(rows)))
    for label in sorted({r["split"] for r in rows}):
        ix = [i for i,r in enumerate(rows) if r["split"]==label]
        pairs, lookup = np.unique([rows[i]["pair"] for i in ix], return_inverse=True)
        w[1:,ix] = rng.multinomial(len(pairs), np.full(len(pairs),1/len(pairs)),size=4000)[:,lookup]
    def totals(key):
        return w @ np.array([row[key] for row in rows])
    def interval(x):
        return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    return dict(n=len(rows), distinct_successors=sum(r["spread"]>1e-12 for r in rows),
                benefit=interval(1-totals("many")/totals("one")),
                action_benefit=interval(1-totals("many_action")/totals("one_action")),
                error_vs_effect=interval(totals("one_action")/totals("action_effect")))


def run(task):
    torch.set_num_threads(2)
    env,push = environment(task)
    rows = []
    for split in ("timing","replication"):
        with np.load(HERE.parent/"witness-study"/split/task/"observations.npz") as pack:
            n = len(pack["eps"])
            actions = pack["actions"].reshape(n,5,5,-1)
            if split=="timing":
                model = model_for(task,actions.shape[-1])
            def starts(key):
                return pack[key][2*n:8*n].reshape(n,6,-1)[:,2]
            pose = starts("state" if task=="pusht" else "qpos")
            vel = pose[:,-2:] if task=="pusht" else starts("qvel")
            for pair,(i,j) in enumerate(pair_starts(pose[:,:5] if task=="pusht" else pose)):
                for q,d in ((i,j),(j,i)):
                    row = measure(env,push,model,task,pose[q],vel[[q,d]],911+q,actions[q,2],actions[[q,d],3],pack)
                    rows.append(dict(split=split,pair=pair,episode=int(pack["eps"][q]),donor=int(pack["eps"][d]),**row))
                if pair%8==0:
                    print(task,split,pair,flush=True)
    env.close()
    (HERE/f"closure-{task}-rows.json").write_text(json.dumps(rows,allow_nan=False))
    result = {s:report([r for r in rows if s=="all" or r["split"]==s]) for s in ("all","timing","replication")}
    (HERE/f"closure-{task}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result,flush=True)


def two_room_control():
    env,_ = environment("tworooms")
    rows=[]
    for split in ("timing","replication"):
        with np.load(HERE.parent/"witness-study"/split/"tworooms"/"observations.npz") as pack:
            n=len(pack["eps"])
            pose=pack["proprio"][2*n:8*n].reshape(n,6,2)[:,2]
            actions=pack["actions"].reshape(n,5,5,2)
            for i,j in pair_starts(pose):
                for q,d in ((i,j),(j,i)):
                    last=[]
                    for s in (q,d):
                        renders=[]
                        for _ in range(2):
                            env.reset(seed=911+q)
                            env._set_state(pose[q].copy())
                            env._set_goal_state(pose[q].copy())
                            frames=[env.render().copy()]
                            for block in (actions[q,2],actions[s,3]):
                                for act in block:
                                    env.step(act)
                                frames.append(env.render().copy())
                            renders.append(frames)
                        np.testing.assert_array_equal(*renders)
                        last.append(renders[0][-1])
                    rows.append(dict(episode=int(pack["eps"][q]),split=split,
                                     actions_changed_pixels=not np.array_equal(*last)))
    env.close()
    result=dict(n=len(rows),identical_replays=len(rows),
                distinct_action_endpoints=sum(r["actions_changed_pixels"] for r in rows),rows=rows)
    (HERE/"tworoom-control.json").write_text(json.dumps(result,indent=2))
    print("TwoRoom:",len(rows),result["distinct_action_endpoints"])


if __name__=="__main__":
    two_room_control() if sys.argv[1]=="tworooms" else run(sys.argv[1])
