"""Freeze forecasts and candidate risk scores before CEM or physics is run."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data import read
from run import HERE, ROOT, DATA, load_model, Embedder
from loss import forecast


def model_for(task, dim):
    model = load_model(DATA / "weights.pt")
    model.action_encoder = Embedder(input_dim=5*dim, emb_dim=192)
    cache = Path("C:/Users/yangliuxiang/.codex/visualizations/2026/11/21/01a1fd49-a647-7491-b5f6-3962112723df/lewm-study-cache")
    weight = {"pusht": DATA/"weights.pt", "reacher": ROOT/"variance-study/reacher/weights.pt"}.get(task, cache/task/"weights.pt")
    model.load_state_dict(torch.load(weight, weights_only=True, map_location="cpu"), strict=True)
    return model.eval()


def anchored(model, images, altered, logged):
    """Subtract the one-step error on each factual history; keep action effects."""
    paths = images[:1].expand(len(altered), 1, -1)
    ac = model.action_encoder(altered)
    ref_ac = model.action_encoder(logged)
    for time in range(5):
        span = slice(max(0,time-2), time+1)
        reference = model.predict(images[None,span], ref_ac[:,span])[:, -1:]
        estimate = model.predict(paths[:,span], ac[:,span])[:, -1:]
        paths = torch.cat((paths, images[None,time+1:time+2] + (estimate-reference)), dim=1)
    return paths[:, -1]


def score(model, images, actions):
    dim = actions.numel()
    directions = torch.eye(dim).reshape(dim, *actions.shape)
    variants = torch.cat([actions[None], actions + .02*directions, actions - .02*directions])
    predictions = forecast(model, images[:1].expand(len(variants),1,-1), variants)
    response = (predictions[1:dim+1] - predictions[dim+1:]).T.double() / .04
    resid = (predictions[0]-images[-1]).double()
    u,s,vh = torch.linalg.svd(response, full_matrices=False)
    ridge = torch.clamp(s.square().mean(), min=1e-8)
    coeff = u.T @ resid
    step = -vh.T @ ((s / (s.square()+ridge)) * coeff)
    # Radius is the RMS length of one sample from the initial unit-variance CEM.
    step *= min(1., dim**.5 / max(1e-8,step.norm().item()))
    moves = torch.stack([actions + .02*step.reshape_as(actions).float(),
                         actions - .02*step.reshape_as(actions).float(),
                         actions])
    reference = anchored(model, images, moves, actions[None])
    assert (reference[2]-images[-1]).abs().max()<3e-4
    on_path = (reference[0]-reference[1])/.04
    return dict(score=float(on_path.norm()), total_error=float(resid.norm()),
                free_response=float((response @ step).norm()), action_step=float(step.norm()),
                goal_motion=float((images[-1]-images[0]).norm()),
                tangent_share=float(coeff[:8].square().sum()/resid.square().sum().clamp_min(1e-12)))


@torch.inference_mode()
def main(task):
    torch.set_num_threads(3)
    path = HERE/"prospective"/task
    path.mkdir(exist_ok=True, parents=True)
    if (path/"scores.json").exists():
        raise FileExistsError("Scores for this cohort were already frozen")
    frames, actions, _, _, eps, indices, state = read(task, prospective=True)
    with np.load(HERE/task/"observations.npz") as old:
        assert not set(eps).intersection(old["eps"])
        if task=="pusht":
            previous = {tuple(s) for s in old["state"][2*len(old["eps"]):]}
            fresh = {tuple(s) for s in state["state"][2*len(eps):]}
            assert not previous.intersection(fresh) and len(fresh)==len(eps)
    scale = json.loads((HERE/task/"scale.json").read_text())
    mu, sd = np.array(scale["mean"]), np.array(scale["sd"])
    model = model_for(task,actions.shape[-1])
    codes = []
    for group in np.array_split(frames,12):
        x = torch.from_numpy(group).permute(0,1,4,2,3).float()/255
        x = (x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
        codes.append(model.encode({"pixels": x})["emb"])
    z = torch.cat(codes)
    controls = torch.tensor((actions-mu)/sd,dtype=torch.float32).reshape(len(eps),5,-1)
    scores = [dict(q=q, episode=int(eps[q]), index=int(indices[q]), **score(model,z[q],controls[q])) for q in range(len(eps))]
    np.savez_compressed(path/"observations.npz", start=z[:,0], goal=z[:,-1], anchors=z,
                        actions=actions, eps=eps, mean=mu, sd=sd, **state)
    contents = json.dumps(scores,indent=2).encode()
    (path/"scores.json").write_bytes(contents)
    print(task,len(scores),hashlib.sha256(contents).hexdigest(),flush=True)


@torch.inference_mode()
def score_bridge(task):
    torch.set_num_threads(1)
    folder=HERE/"prospective"/task
    dest=folder/"bridge-scores.json"
    if dest.exists() or (folder/"cem-physics.json").exists() or (folder/"centered-physics.json").exists():
        raise FileExistsError("This prospective ablation must precede outcome observation")
    with np.load(folder/"observations.npz") as dataset:
        actions=dataset["actions"]
        controls=torch.tensor((actions-dataset["mean"])/dataset["sd"],dtype=torch.float32).reshape(len(actions),5,-1)
        starts=torch.from_numpy(dataset["start"])
        goals=torch.from_numpy(dataset["goal"])
    model=model_for(task,actions.shape[-1])
    weights=torch.linspace(0,1,6)[:,None]
    predictions=[]
    for q,control in enumerate(controls):
        path=starts[q:q+1,None]
        ac=model.action_encoder(control[None])
        for k in range(5):
            s=slice(max(0,k-2),k+1)
            next_state=model.predict(path[:,s],ac[:,s])[:,-1:]
            path=torch.cat((path,next_state),dim=1)
        bridge=path[0]+weights*(goals[q]-path[0,-1])
        bridge[-1]=goals[q]
        predictions.append(dict(q=q,score=score(model,bridge,control)["score"]))
    content=json.dumps(predictions,indent=2).encode()
    dest.write_bytes(content)
    (folder/"bridge-sha256.txt").write_text(hashlib.sha256(content).hexdigest())


if __name__=="__main__":
    (score_bridge if "--bridge" in sys.argv else main)(sys.argv[1])
