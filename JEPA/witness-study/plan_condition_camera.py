"""Replan the two fixed reversal examples using native start and goal camera inputs."""
import hashlib
import json
import sys

import numpy as np
import torch

from cem import main as cem
from first_hit import reset
from gradient_conflict import first
from physics import environment
from plan_condition import BASE,DEST,ROOT,TASK,cases,load,model_for


def setup(batch):
    source=BASE if batch=="new" else ROOT/batch
    file=(BASE if batch=="new" else DEST/batch)/"equivalent-results.json"
    case=load(file)["example"]
    folder,pack,pairs,actions=cases(TASK,source)
    q=case["q"]
    i=next(i for i,r in enumerate(pairs) if r["q"]==q and r["episode"]==case["episode"])
    return case,pack,actions[i],BASE/"native-camera"/batch


def prepare(batch):
    case,pack,actions,dest=setup(batch)
    q=case["q"]
    env,push=environment(TASK)
    frames=[]
    for world in case["worlds"]:
        state={**pack,"qvel":pack["qvel"].copy()}
        state["qvel"][2*q]=world["v"]
        _,goal=reset(TASK,env,push,state,q,True)
        a=env.render().copy()
        env.set_state(goal,pack["qvel"][2*q+1])
        b=env.render().copy()
        frames.append(np.stack([a,b]))
    np.testing.assert_equal(*frames)
    torch.set_num_threads(1)
    model=model_for(TASK,2)
    with torch.inference_mode():
        x=torch.from_numpy(frames[0]).permute(0,3,1,2)[None].float()/255
        x=(x-torch.tensor([.485,.456,.406])[None,None,:,None,None])/torch.tensor([.229,.224,.225])[None,None,:,None,None]
        z=model.encode({"pixels":x})["emb"][0].numpy()
    archive=np.stack([pack["start"][q],pack["goal"][q]])
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"camera.json").write_text(json.dumps(dict(q=q,episode=case["episode"],
             frame_hashes=[hashlib.sha256(img.tobytes()).hexdigest() for img in frames[0]],
             archive_l2=np.linalg.norm(z-archive,axis=1).tolist())))
    for side,arm in enumerate(("a","b")):
        p=dest/arm
        p.mkdir(exist_ok=True)
        assert not (p/"prediction-sha256.txt").exists()
        np.savez_compressed(p/"observations.npz",eps=[case["episode"]],start=z[:1],goal=z[1:],actions=actions[side:side+1])
        blob=json.dumps([dict(q=q,episode=case["episode"])]).encode()
        (p/"scores.json").write_bytes(blob)
        (p/"frozen-sha256.txt").write_text(hashlib.sha256(blob).hexdigest())


def search(batch,arm):
    case,_,_,dest=setup(batch)
    cem(TASK,prospective=True,pair_repeat_seed=case["seed"]-case["q"],audit_folder=dest/arm)


def compare(batch):
    case,pack,actions,dest=setup(batch)
    env,push=environment(TASK)
    q=case["q"]
    plans=[np.load(dest/arm/f"seed-{case['seed']-q}-actions.npy")[0] for arm in ("a","b")]
    hits=[]
    for w in case["worlds"]:
        data={**pack,"qvel":pack["qvel"].copy()}
        data["qvel"][2*q]=w["v"]
        assert all(first(TASK,env,push,data,q,a) for a in actions)
        hits.append([first(TASK,env,push,data,q,a) for a in plans])
    result=dict(batch=batch,q=q,episode=case["episode"],archive=case["first"],native=hits)
    (dest/"results.json").write_text(json.dumps(result))
    print(result)


if __name__=="__main__":
    {"prepare":prepare,"search":search,"compare":compare}[sys.argv[1]](*sys.argv[2:])
