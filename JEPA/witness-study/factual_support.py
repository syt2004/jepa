"""Separate neighborhood supervision from the information in the original trajectories."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from neighbor_forecast import squared_distance
from prospective_report import auc_pairs

ROOT = Path(__file__).resolve().parent
TASKS = ("tworooms", "reacher", "pusht", "cube")
COHORTS = ("prospective", "timing", "task-units")
FIELD = {"cube": "qpos", "reacher": "qpos", "pusht": "state", "tworooms": "proprio"}


def recorded(task, folder):
    with np.load(folder / "observations.npz") as d:
        n = len(d["eps"])
        pos = d[FIELD[task]][:2*n].reshape(n, 2, -1)
        if task == "cube":
            pos = pos[..., -7:-4]
        if task == "pusht":
            pos = pos[..., :5]
        a = ((d["actions"] - d["mean"]) / d["sd"]).reshape(n, -1)
        return dict(episode=d["eps"], start=d["start"].reshape(n, -1),
                    goal=d["goal"].reshape(n, -1), actions=a,
                    motion=(pos[:, 1] - pos[:, 0]).astype(float))


def units(task, x):
    if task == "reacher":
        return np.abs(x).max(-1) / .05
    if task == "pusht":
        theta = np.abs(np.arctan2(np.sin(x[..., 4]), np.cos(x[..., 4])))
        return np.maximum(np.linalg.norm(x[..., :4], axis=-1)/20, theta/(np.pi/9))
    return np.linalg.norm(x, axis=-1) / (.04 if task == "cube" else 16)


def outcomes(folder):
    rows = json.loads((folder / "cem-physics.json").read_text())
    assert all(row["logged_success"] for row in rows)
    return np.array([not r["chosen_success"] for r in rows])


def kernel(d):
    order = np.argsort(d, axis=1, kind="stable")[:, :8]
    near = np.take_along_axis(d, order, axis=1)
    weight = np.exp(-near / np.maximum(near[:, -1:], 1e-12))
    return order, weight / weight.sum(axis=1, keepdims=True)


def predict(task, ref, q, y):
    assert set(ref["episode"]).isdisjoint(q["episode"])
    distances = {}
    for key in ("start", "goal", "actions"):
        scale = squared_distance(ref[key], ref[key])
        scale = np.median(scale[np.triu_indices(len(y), 1)])
        distances[key] = squared_distance(q[key], ref[key]) / scale
    full = sum(distances.values())
    result = {}
    for name, dist in {**distances, "visual": distances["start"]+distances["goal"], "full": full}.items():
        idx, w = kernel(dist)
        result["risk_"+name] = (w*y[idx]).sum(1)
    result["visual_motion"] = np.linalg.norm(q["goal"]-q["start"], axis=1)
    result["native_motion"] = units(task, q["motion"])
    # A factual state-based diagnostic: local action diversity changes how often
    # the same initial scene would satisfy the same displacement requirement.
    ii, w = kernel(distances["start"])
    result["native_alternative"] = (w*np.log1p(units(task, ref["motion"][ii]-q["motion"][:, None]))).sum(1)
    displacement = ref["goal"]-ref["start"]
    diff = displacement[ii]-(q["goal"]-q["start"])[:, None]
    result["visual_alternative"] = (w*np.log1p(np.linalg.norm(diff, axis=2))).sum(1)
    # Privileged coordinates are confined to the archive when producing this
    # image-only estimate of the recorded task displacement for a new plan.
    own_idx, own_w = kernel(full)
    result["estimated_motion"] = (own_w*np.log1p(units(task,ref["motion"]))[own_idx]).sum(1)
    block = ref["actions"].reshape(len(y), 25, -1).mean(axis=1)
    covariance = (block-block.mean(axis=0)).T @ (displacement-displacement.mean(axis=0))
    _, singular, basis = np.linalg.svd(covariance, full_matrices=False)
    basis = basis[singular > singular[0]*1e-6]
    result["action_projection"] = np.linalg.norm((q["goal"]-q["start"]) @ basis.T, axis=1)
    return result


def scores_for(task, folder, refs):
    from task_units import readout, error_units
    ref, y = pooled(task, refs)
    q = recorded(task, folder)
    scores = predict(task, ref, q, y)
    decode = readout(task, refs)
    scores["decoded_motion"] = error_units(task, decode(q["goal"]), decode(q["start"]), local=True)
    return scores


def pooled(task, folders):
    clips = [recorded(task, f) for f in folders]
    ref = {k: np.concatenate([r[k] for r in clips]) for k in clips[0]}
    return ref, np.concatenate([outcomes(f) for f in folders])


def screen():
    out = {}
    for task in TASKS:
        folders = [ROOT / k / task for k in COHORTS]
        task_rows = []
        for q in folders:
            scores = scores_for(task, q, [f for f in folders if f != q])
            truth = outcomes(q)
            task_rows.append({k:float(auc_pairs(v, truth).mean()) for k,v in scores.items()})
        out[task] = task_rows
    return out


def freeze(task):
    import torch
    from data import read
    from prospective import model_for
    dest = ROOT/"factual-support"/task
    dest.mkdir(parents=True, exist_ok=True)
    assert not any((dest/name).exists() for name in ("scores.json", "cem-actions.npy", "cem-physics.json"))
    frames, actions, _, _, ids, ix, state = read(task, prospective="factual")
    for old in [ROOT/task, *(ROOT/f/task for f in ("prospective","timing","replication"))]:
        with np.load(old/"observations.npz") as d:
            assert set(ids).isdisjoint(d["eps"])
            if task=="pusht":
                poses = set(map(tuple,state["state"][-len(ids):]))
                assert len(poses)==9 and poses.isdisjoint(map(tuple,d["state"][-len(d["eps"]):]))
                last=state["state"][-len(ids):]
                assert all(len(set(map(tuple,last[ids//101==j])))==1 for j in np.unique(ids//101))
    scale = json.loads((ROOT/task/"scale.json").read_text())
    torch.set_num_threads(2)
    model = model_for(task,actions.shape[-1])
    codes = []
    with torch.inference_mode():
        for group in np.array_split(frames, 8):
            x = torch.from_numpy(group).permute(0,1,4,2,3).float()/255
            x = (x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
            codes.append(model.encode({"pixels":x})["emb"].numpy())
    z = np.concatenate(codes)
    np.savez_compressed(dest/"observations.npz", start=z[:,0],goal=z[:,-1],actions=actions,
                        eps=ids,idx=ix,mean=scale["mean"],sd=scale["sd"],**state)
    vals = scores_for(task, dest, [ROOT/f/task for f in COHORTS])
    rows = [dict(q=i,episode=int(e),**{k:float(v[i]) for k,v in vals.items()}) for i,e in enumerate(ids)]
    content = json.dumps(rows, indent=2, allow_nan=False).encode()
    (dest/"scores.json").write_bytes(content)
    (dest/"frozen-sha256.txt").write_text(hashlib.sha256(content).hexdigest())
    print(task, len(ids), "frozen",flush=True)


if __name__ == "__main__":
    if len(sys.argv)>1:
        freeze(sys.argv[1])
        sys.exit()
    summary = screen()
    dest = ROOT / "factual-support"
    dest.mkdir(exist_ok=True)
    (dest / "screening.json").write_text(json.dumps(summary, indent=2))
    for key in summary[TASKS[0]][0]:
        means = [np.mean([d[key] for d in summary[t]]) for t in TASKS]
        print(key, np.round(means,3), round(np.mean(means),3))
