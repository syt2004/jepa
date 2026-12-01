"""Transfer historical physical search displacements onto a demonstrated trajectory."""
import hashlib
import json
import sys

import numpy as np
import torch

from conditional_support import distance, scale
from first_hit import reset
from gradient_conflict import first
from optimizer_memory import ROOT, TRAIN, TEST, archive, read
from physical_risk import trajectory
from physics import environment
from prospective import model_for
from task_units import FIELD, decode_state, encode_state, native

OUT = ROOT/"path-margin"
NAT = "factual-support"
METHODS = ("track","opposite","margin","image","line")


def group(task,episode):
    return episode//101 if task=="pusht" else episode


def rows_for(task,batch,searched=False):
    if batch!=NAT:
        pack,_,rows = archive(task,batch,searched)
        return pack,rows
    folder = ROOT/batch/task
    with np.load(folder/"observations.npz") as z:
        pack = dict(z)
    if searched:
        plans = np.load(folder/"cem-actions.npy")
    rows = []
    for q,e in enumerate(pack["eps"]):
        r = dict(q=q,episode=int(e),group=group(task,int(e)),raw=pack["actions"][q:q+1],
                 h=pack["start"][q],g=pack["goal"][q])
        if searched:
            r["plans"] = plans[q][None,None]
        rows.append(r)
    return pack,rows


def replay_path(task,env,push,pack,q,action):
    reset(task,env,push,pack,q,False)
    path = []
    for u in action:
        obs,_,_,trunc,_ = env.step(u.astype(float) if task=="pusht" else u)
        assert not trunc
        if task=="cube":
            state = env._data.joint("object_joint_0").qpos[:3]
        elif task=="pusht":
            state = native(task,obs["state"])
        elif task=="tworooms":
            state = env.agent_position.numpy()
        else:
            state = env.info["qpos"]
        path.append(np.array(state,copy=True))
    return np.array(path)


def delta(task,x,y):
    d = np.array(x-y,dtype=float)
    if task=="pusht":
        d[...,4] = np.arctan2(np.sin(d[...,4]),np.cos(d[...,4]))
    return d


def errors(task,r):
    if task=="pusht":
        angle = np.arctan2(np.sin(r[...,4]),np.cos(r[...,4]))
        return np.maximum(np.linalg.norm(r[...,:4],axis=-1)/20,np.abs(angle)/(np.pi/9))
    if task=="reacher":
        return np.abs(r).max(-1)/.05
    return np.linalg.norm(r,axis=-1)/(.04 if task=="cube" else 16.)


def risk(task,offset,bank):
    best = errors(task,offset[None]+bank).min(-1)
    return float(np.mean(best>1 if task=="cube" else best>=1))


def decoder(task,records):
    z = np.concatenate([[r["h"],r["g"]] for r in records]).reshape(2*len(records),-1)
    state = encode_state(task,np.concatenate([r["sg"] for r in records]))
    center = state.mean(0)
    band = scale(z)
    kernel = np.exp(-distance(z,z)/band)
    weights = np.linalg.solve(kernel+.01*np.eye(len(z)),state-center)
    def decode(x):
        return decode_state(task,np.exp(-distance(x,z)/band)@weights+center)
    return decode


def interpolate(x):
    if x.shape[0]==2:
        times = [0,25]
    else:
        times = np.arange(0,26,5)
    return np.stack([np.interp(np.arange(1,26),times,a) for a in x.T],axis=1)


@torch.inference_mode()
def freeze(task):
    torch.set_num_threads(1)
    dest = OUT/f"{task}-scores.json"
    assert not dest.exists()
    env,push = environment(task)
    batches = {s:rows_for(task,s) for s in (*TEST,NAT)}
    forbidden = {r["group"] for _,rows in batches.values() for r in rows}
    train = []
    for batch in TRAIN:
        pack,rows = rows_for(task,batch,True)
        for r in rows:
            if r["group"] in forbidden:
                continue
            q = r["q"]
            paths = [replay_path(task,env,push,pack,q,a) for a in r["raw"]]
            edits = [delta(task,replay_path(task,env,push,pack,q,a),paths[i])
                     for seed in r["plans"] for i,a in enumerate(seed)]
            train.append(dict(h=r["h"],g=r["g"],sg=native(task,pack[FIELD[task]][2*q:2*q+2]),
                              edits=edits,group=r["group"]))
    assert len(train)>=8
    decode = decoder(task,train)
    model = model_for(task,len(pack["sd"]))
    embeds = [np.stack([r[k] for r in train]).reshape(len(train),-1) for k in ("h","g")]
    bands = [scale(x) for x in embeds]
    table = []
    for batch,(pack,rows) in batches.items():
        for r in rows:
            q = r["q"]
            metric = sum(distance(r[k].reshape(1,-1),bank)[0]/bw for k,bank,bw in zip(("h","g"),embeds,bands))
            near = np.argsort(metric,kind="stable")[:8]
            bank = np.concatenate([train[j]["edits"] for j in near])
            assert len(bank)==32
            real_goal = native(task,pack[FIELD[task]][2*q+1])
            scores = {k:[] for k in METHODS}
            z = torch.from_numpy(r["h"]).reshape(1,1,-1).expand(len(r["raw"]),1,-1)
            u = torch.tensor((r["raw"]-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(len(z),5,-1)
            zpath = torch.cat([z,trajectory(model,z,u)],1).numpy()
            decoded = decode(zpath.reshape(-1,zpath.shape[-1])).reshape(len(z),6,-1)
            h,g = decode(np.stack([r["h"],r["g"]]).reshape(2,-1))
            line = interpolate(np.stack([delta(task,h,g),np.zeros_like(h)]))
            for a,positions in zip(r["raw"],decoded,strict=True):
                true_offset = delta(task,replay_path(task,env,push,pack,q,a),real_goal)
                learned = delta(task,positions,positions[-1])
                if task=="pusht":
                    learned[:,4] = np.unwrap(learned[:,4])
                    learned[:,4] -= learned[-1,4]
                if task=="reacher":
                    learned = np.unwrap(learned,axis=0)
                    learned -= learned[-1].copy()
                for k,value in zip(METHODS,(risk(task,true_offset,bank),risk(task,true_offset,-bank),
                    float(errors(task,true_offset).min()),risk(task,interpolate(learned),bank),
                    risk(task,line,bank)),strict=True):
                    scores[k].append(value)
            table.append(dict(batch=batch,q=q,episode=r["episode"],group=r["group"],scores=scores))
    blob = json.dumps(dict(donors=len(train),rows=table),allow_nan=False).encode()
    dest.write_bytes(blob)
    dest.with_suffix(".sha256").write_text(hashlib.sha256(blob).hexdigest())
    print(task,len(train),len(table),"sealed",flush=True)


def intervene(task):
    f = OUT/f"{task}-scores.json"
    assert hashlib.sha256(f.read_bytes()).hexdigest()==f.with_suffix(".sha256").read_text()
    forecasts = read(f)["rows"]
    env,push = environment(task)
    table = []
    for batch in (*TEST,NAT):
        pack,rows = rows_for(task,batch,True)
        if batch==NAT:
            old = {r["q"]:[[r["after"]["first"]]] for r in read(ROOT/"first-hit"/task/"paths-natural.json")}
        else:
            old = {r["q"]:r["after"] for r in read(ROOT/"optimizer-memory"/f"{task}-results.json") if r["split"]==batch}
        for r,score in zip(rows,[x for x in forecasts if x["batch"]==batch],strict=True):
            q = r["q"]
            assert (q,r["episode"])==(score["q"],score["episode"])
            actual,reflection = [],[]
            for seed in r["plans"]:
                forward,reverse = [],[]
                for a,b in zip(r["raw"],seed,strict=True):
                    reflected = 2*a.astype(float)-b
                    np.testing.assert_allclose(b-a,a-reflected,rtol=1e-6,atol=1e-6)
                    forward.append(first(task,env,push,pack,q,b))
                    reverse.append(first(task,env,push,pack,q,reflected))
                actual.append(forward)
                reflection.append(reverse)
            table.append(dict(**score,task=task,actual=actual,reflected=reflection,previous=old[q]))
    (OUT/f"{task}-trials.json").write_text(json.dumps(table,allow_nan=False))
    print(task,len(table),"replayed",flush=True)


def bounded(task):
    env,push = environment(task)
    box = env.action_space
    table = []
    for batch in (*TEST,NAT):
        pack,rows = rows_for(task,batch,True)
        for r in rows:
            centers = np.clip(r["raw"].astype(float),box.low,box.high)
            limits = np.minimum(centers-box.low,box.high-centers)
            actual,reflected,retained = [],[],[]
            for seed in r["plans"]:
                diff = seed-r["raw"]
                move = np.clip(diff,-limits,limits)
                plus,minus = centers+move,centers-move
                assert np.all(plus>=box.low) and np.all(plus<=box.high)
                assert np.all(minus>=box.low) and np.all(minus<=box.high)
                np.testing.assert_allclose(plus-centers,centers-minus,atol=1e-12)
                actual.append([first(task,env,push,pack,r["q"],a) for a in plus])
                reflected.append([first(task,env,push,pack,r["q"],a) for a in minus])
                retained.append((np.square(move).sum((1,2))/np.square(diff).sum((1,2))).tolist())
            table.append(dict(task=task,batch=batch,q=r["q"],episode=r["episode"],group=r["group"],
                              changed_center=int(np.any(centers!=r["raw"],axis=(1,2)).sum()),
                              actual=actual,reflected=reflected,energy_fraction=retained))
    (OUT/f"{task}-bounded.json").write_text(json.dumps(table,allow_nan=False))
    print(task,len(table),"bounded",flush=True)


def half_step(task):
    f = OUT/f"{task}-scores.json"
    assert hashlib.sha256(f.read_bytes()).hexdigest()==f.with_suffix(".sha256").read_text()
    env,push = environment(task)
    out = []
    for batch in (*TEST,NAT):
        pack,rows = rows_for(task,batch,True)
        for r in rows:
            after = [[first(task,env,push,pack,r["q"],a+(b-a)/2)
                      for a,b in zip(r["raw"],seed,strict=True)] for seed in r["plans"]]
            out.append(dict(batch=batch,q=r["q"],episode=r["episode"],half=after))
    (OUT/f"{task}-half.json").write_text(json.dumps(out,allow_nan=False))
    print(task,len(out),"half",flush=True)


if __name__=="__main__":
    {"freeze":freeze,"replay":intervene,"bounded":bounded,"half":half_step}[sys.argv[1]](sys.argv[2])
