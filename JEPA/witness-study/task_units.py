"""Cross-query susceptibility in native units. 'own' forecasts require the completed search."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from loss import forecast
from physics import environment
from prospective import HERE, model_for

OUT=HERE/"task-units"
FIELD={"cube":"qpos","reacher":"qpos","pusht":"state","tworooms":"proprio"}


def load(folder):
    with np.load(folder/"observations.npz") as f:
        return {key:f[key] for key in f.files}


def pack_test(task):
    dest=OUT/task
    dest.mkdir(exist_ok=True)
    if (dest/"observations.npz").exists():
        return
    collected={}
    for folder,subset in [(HERE/task,np.arange(32,64)),(HERE/"replication"/task,np.arange(16))]:
        d=load(folder)
        for key in ("eps","start","goal","actions"):
            collected.setdefault(key,[]).append(d[key][subset])
        for key in (FIELD[task],"qvel"):
            if key in d:
                collected.setdefault(key,[]).append(d[key][(2*subset[:,None]+[0,1]).ravel()])
    full={k:np.concatenate(v) for k,v in collected.items()}
    assert len(set(full["eps"]))==48
    np.savez_compressed(dest/"observations.npz",**full,mean=d["mean"],sd=d["sd"])


def native(task,values):
    if task=="cube":
        return values[...,-7:-4]
    if task=="pusht":
        return values[...,:5]
    return values


def encode_state(task,s):
    if task=="pusht":
        return np.c_[s[:,:4],np.cos(s[:,4]),np.sin(s[:,4])]
    if task=="reacher":
        return np.c_[np.cos(s),np.sin(s)]
    return s


def decode_state(task,y):
    if task=="reacher":
        return np.arctan2(y[...,2:],y[...,:2])
    if task=="pusht":
        return np.concatenate((y[...,:4],np.arctan2(y[...,5:6],y[...,4:5])),axis=-1)
    return y


def error_units(task,s,g,local=False):
    diff=np.asarray(s)-np.asarray(g)
    if task=="pusht":
        angle=np.abs(np.arctan2(np.sin(diff[...,4]),np.cos(diff[...,4])))
        return np.maximum(np.linalg.norm(diff[...,:4],axis=-1)/20,angle/(np.pi/9))
    if task=="reacher":
        if local: diff=np.arctan2(np.sin(diff),np.cos(diff))
        return np.max(np.abs(diff),axis=-1)/.05
    return np.linalg.norm(diff,axis=-1)/(.04 if task=="cube" else 16.)


def readout(task,sources):
    zs=[];ys=[]
    for src in sources:
        d=load(src); n=len(d["eps"])
        z=np.stack([d["start"],d["goal"]],axis=1).reshape(2*n,-1)
        state=d[FIELD[task]][:2*n]
        if src.parent.name=="timing":
            z=d["anchors"].reshape(6*n,-1);state=d[FIELD[task]][2*n:8*n]
        zs.append(z);ys.append(encode_state(task,native(task,state)))
    z=np.concatenate(zs).astype(np.float64)
    y=np.concatenate(ys).astype(np.float64)
    bias=y.mean(0)
    def squared(a,b):
        return np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)
    distances=squared(z,z)
    bandwidth=np.median(distances[np.triu_indices(len(z),1)])
    kernel=np.exp(-distances/bandwidth)
    kernel.flat[::len(kernel)+1]+=.01
    weights=np.linalg.solve(kernel,y-bias)
    return lambda v:decode_state(task,np.exp(-squared(np.atleast_2d(v).astype(float),z)/bandwidth)@weights+bias)


def donor_bank(sources):
    edits=[]
    for src in sources:
        with np.load(src/"observations.npz") as f:
            a=f["actions"]
        delta=np.load(src/"cem-actions.npy")-a
        selected=np.random.default_rng(226111).permutation(len(a))[:8//len(sources)]
        edits.extend(delta[selected])
    return np.array(edits)


def gather(task,fold):
    folders=[HERE/k/task for k in ("prospective","timing")]
    target=OUT/task if fold=="test" else HERE/fold/task
    sources=[x for x in folders if x!=target]
    d=load(target)
    for src in sources:
        with np.load(src/"observations.npz") as f:
            assert set(d["eps"]).isdisjoint(f["eps"])
    return target,sources,d


@torch.inference_mode()
def predict(task,fold,own=False):
    torch.set_num_threads(2)
    target,sources,d=gather(task,fold)
    dest=OUT/task/(fold+("-own.json" if own else "-scores.json"))
    if dest.exists():
        return
    if fold=="test" and not own and (target/"cem-actions.npy").exists():
        raise RuntimeError("A prospective score must predate CEM")
    read=readout(task,sources)
    bank=donor_bank(sources)
    acts=d["actions"];m=model_for(task,acts.shape[-1])
    rows=[]
    phys_goal=native(task,d[FIELD[task]][1:2*len(acts):2])
    chosen=np.load(target/"cem-actions.npy") if own else None
    for i,a in enumerate(acts):
        variants=chosen[i:i+1] if own else a[None]+bank
        batch=np.concatenate([a[None],variants])
        batch=torch.tensor((batch-d["mean"])/d["sd"],dtype=torch.float32).reshape(len(batch),5,-1)
        h=torch.from_numpy(d["start"][i]).expand(len(batch),1,-1)
        p=forecast(m,h,batch).numpy()
        shift=p[1:]-p[0]
        g=d["goal"][i:i+1]
        ref=read(g)
        displacement=error_units(task,read(g+shift),ref,local=True)
        rows.append(dict(q=i,episode=int(d["eps"][i]),score=float(np.log1p(displacement).mean()),
                         latent=float(np.log1p(np.linalg.norm(shift,axis=-1)).mean()),
                         residual=float(np.linalg.norm(p[0]-g)),readout_error=float(error_units(task,ref,phys_goal[i],local=True)[0]),
                         delta=displacement.tolist()))
    content=json.dumps(rows,indent=2).encode()
    dest.write_bytes(content)
    if fold=="test" and not own:
        (target/"scores.json").write_bytes(content)
        (target/"frozen-sha256.txt").write_text(hashlib.sha256(content).hexdigest())


def physical(task,fold,matched=False):
    target,sources,d=gather(task,fold)
    dest=OUT/task/(fold+("-matched.json" if matched else "-physical.json"))
    if dest.exists(): return
    env,push=environment(task)
    bank=donor_bank(sources)
    if matched:
        own=np.load(target/"cem-actions.npy")-d["actions"]
        donor_norm=np.linalg.norm((bank/d["sd"]).reshape(len(bank),-1),axis=1)
    rows=[]
    # Always audit the identity and include it in each query's denominator check.
    for i,a in enumerate(d["actions"]):
        raw=d[FIELD[task]]
        g=native(task,raw[2*i+1])
        values=[]
        changes=bank
        if matched:
            length=np.linalg.norm(own[i]/d["sd"])
            changes=bank*(length/donor_norm)[:,None,None]
            np.testing.assert_allclose(np.linalg.norm((changes/d["sd"]).reshape(len(bank),-1),axis=1),length)
        for candidate in np.concatenate((a[None],a[None]+changes)):
            if task=="pusht":
                push.configure(env,911+i,raw[2*i],None)
                final=native(task,push.execute(env,candidate)[0])
            else:
                env.reset(seed=911+i)
                if task=="tworooms":
                    env._set_state(raw[2*i]);env._set_goal_state(g)
                else:
                    env.set_state(raw[2*i],d["qvel"][2*i])
                    if task=="cube":
                        adr=int(env._model.jnt_qposadr[env._model.joint("object_joint_0").id])
                        assert adr==raw.shape[-1]-7
                        env.set_target_pos(0,g,raw[2*i+1,adr+3:adr+7])
                for control in candidate: env.step(control)
                if task=="cube": final=env._data.joint("object_joint_0").qpos[:3].copy()
                elif task=="tworooms": final=env.agent_position.numpy().copy()
                else: final=env.info["qpos"].copy()
            values.append(float(error_units(task,final,g)))
        rows.append(dict(q=i,episode=int(d["eps"][i]),logged=values[0],delta=values[1:],
                         score=float(np.log1p(values[1:]).mean())))
    dest.write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    task,stage=sys.argv[1:3]
    pack_test(task)
    if stage=="forecast":
        for fold in ("test","prospective","timing"):
            predict(task,fold)
            if fold!="test":predict(task,fold,own=True)
    elif stage=="physical":
        for fold in ("test","prospective","timing"):physical(task,fold)
    elif stage=="own":
        predict(task,"test",own=True)
    elif stage=="matched":
        physical(task,"test",matched=True)
