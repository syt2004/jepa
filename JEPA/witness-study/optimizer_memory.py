"""Predict the difference between two optimized actions from pre-search inputs."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from conditional_support import distance, scale
from first_hit import trace
from loss import forecast
from physical_risk import trajectory
from physics import environment
from prospective import model_for
from task_units import error_units, native

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "optimizer-memory"
SEEDS = {"support-holdout": (651701, 976481), "equal-source": (423761, 807371),
         "probability": (713413, 824953), "mean-edit": (932307, 569219)}
TRAIN = ("support-holdout", "equal-source")
TEST = ("probability", "mean-edit")
METHODS = ("identity", "uniform", "geometry", "reversed")


def read(path):
    return json.loads(path.read_bytes())


def archive(task, split, searched=False):
    folder = ROOT / split / task
    arms = ("a", "b") if split in ("equal-source", "mean-edit") else ("original", "alternative")
    with np.load(folder / "test.npz") as z:
        pack = dict(z)
    rows = [r for r in read(folder / "initial.json") if "fraction" in r]
    qs = [r["q"] for r in rows]
    starts, outputs = [], []
    for arm in arms:
        loc = folder / arm
        index = {r["q"]: i for i, r in enumerate(read(loc / "scores.json"))}
        ix = [index[q] for q in qs]
        with np.load(loc / "observations.npz") as z:
            np.testing.assert_array_equal(z["eps"][ix], pack["eps"][qs])
            np.testing.assert_array_equal(z["start"][ix], pack["start"][qs])
            starts.append(z["actions"][ix])
        if searched:
            outputs.append(np.stack([np.load(loc / f"seed-{s}-actions.npy")[ix] for s in SEEDS[split]], axis=1))
    raw = np.stack(starts, axis=1)
    u = ((raw-pack["mean"])/pack["sd"]).reshape(len(qs), 2, -1)
    result = []
    for i, r in enumerate(rows):
        q, e = r["q"], r["episode"]
        item = dict(q=q, episode=e, group=e//101 if task=="pusht" else e, split=split,
                    h=pack["start"][q], g=pack["goal"][q], m=u[i].mean(0),
                    d=(u[i,1]-u[i,0])/2, raw=raw[i])
        if searched:
            plans = np.stack([out[i] for out in outputs], axis=1)
            opt = ((plans-pack["mean"])/pack["sd"]).reshape(2,2,-1)
            item.update(y=(opt[:,1]-opt[:,0])/2, center=opt.mean(1)-item["m"], plans=plans)
        result.append(item)
    return pack, arms, result


def directions(model, r):
    d = r["d"]
    u = torch.tensor(r["m"], dtype=torch.float32).reshape(5,-1)
    basis = .02*torch.eye(u.numel()).reshape(-1,*u.shape)
    a = torch.cat([u+basis,u-basis])
    h = torch.from_numpy(r["h"]).reshape(1,1,-1).expand(len(a),1,-1)
    plus, minus = forecast(model,h,a).numpy().astype(float).reshape(2,len(d),-1)
    jac = (plus-minus)/.04
    gram = jac@jac.T
    H = np.linalg.solve(gram+max(1e-10,gram.diagonal().mean())*np.eye(len(d)),gram)
    reverse = np.arange(len(d)).reshape(5,-1)[::-1].ravel()
    def perp(v):
        return v - d*(d@v)/max(1e-20,d@d)
    v = perp(H@d)
    control = perp(H[np.ix_(reverse,reverse)]@d)
    return v, control*np.linalg.norm(v)/max(1e-15,np.linalg.norm(control))


@torch.inference_mode()
def freeze(task):
    torch.set_num_threads(1)
    train = [r for split in TRAIN for r in archive(task,split,True)[2]]
    test = [r for split in TEST for r in archive(task,split)[2]]
    hold = {r["group"] for r in test}
    train = [r for r in train if r["group"] not in hold]
    assert len(train)>=8
    model = model_for(task,train[0]["raw"].shape[-1])
    for r in train+test:
        r["v"],r["control"] = directions(model,r)
    d,v,y = [np.stack([r[k] if k!="y" else r[k].mean(0) for r in train]) for k in ("d","v","y")]
    alpha = max(0.,float((d*y).sum()/(d*d).sum()))
    beta = max(0.,float(-(v*(y-alpha*d)).sum()/max(1e-20,(v*v).sum())))
    metric = 0.
    for k in ("h","g"):
        bank = np.stack([r[k] for r in train]).reshape(len(train),-1)
        query = np.stack([r[k] for r in test]).reshape(len(test),-1)
        metric += distance(query,bank)/scale(bank)
    records = []
    for r,order in zip(test,np.argsort(metric,axis=1,kind="stable"),strict=True):
        m,d = r["m"],r["d"]
        vectors = np.stack([d,alpha*d,alpha*d-beta*r["v"],alpha*d-beta*r["control"]])
        centers = m + np.concatenate([train[i]["center"] for i in order[:8]])
        plans = centers[None,:,None,:] + vectors[:,None,None,:]*np.array([-1,1])[None,None,:,None]
        a = torch.tensor(plans,dtype=torch.float32).reshape(-1,5,len(d)//5)
        h = torch.from_numpy(r["h"]).reshape(1,1,-1).expand(len(a),1,-1)
        g = torch.from_numpy(r["g"]).reshape(1,1,-1)
        costs = (trajectory(model,h,a)-g).square().sum(-1).amin(-1).reshape(4,16,2).mean(1).numpy()
        records.append(dict(split=r["split"],q=r["q"],episode=r["episode"],group=r["group"],
                            scores=(costs[:,1]-costs[:,0]).tolist(),vectors=vectors.tolist()))
    blob = json.dumps(dict(alpha=alpha,beta=beta,train=len(train),rows=records),allow_nan=False).encode()
    path = OUT/f"{task}-forecast.json"
    if path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
        path.with_suffix(".sha256").write_text(hashlib.sha256(blob).hexdigest())
    print(task,len(train),len(test),alpha,beta,flush=True)


def evaluate(task):
    path = OUT/f"{task}-forecast.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==path.with_suffix(".sha256").read_text()
    preds = read(path)["rows"]
    env,push = environment(task)
    results = []
    for split in TEST:
        pack,arms,rows = archive(task,split,True)
        folder = ROOT/split/task
        if split=="probability":
            checks = [{arm:{v["q"]:v for v in values} for arm,values in read(folder/f"physical-{s}.json").items()} for s in SEEDS[split]]
            if task=="cube":
                # Preserve the original simulator reset order, including unpaired originals.
                cube_paths = {}
                for s,seed in enumerate(SEEDS[split]):
                    cube_env,cube_push = environment(task)
                    for arm in arms:
                        loc = folder/arm
                        actions = np.load(loc/f"seed-{seed}-actions.npy")
                        for meta,action in zip(read(loc/"scores.json"),actions,strict=True):
                            key = meta["q"]
                            old = checks[s][arm][key]
                            path_result = trace(task,cube_env,cube_push,pack,key,action)
                            final = cube_env._data.joint("object_joint_0").qpos[:3].copy()
                            goal = native(task,pack["qpos"][2*key+1])
                            error = float(error_units(task,final,goal))
                            cube_paths[s,arm,key] = dict(first=path_result["first"],new_error=error,
                                old_error=old["error"],terminal_match=(path_result["terminal"]!=old["failed"]))
                    cube_env.close()
                (OUT/"cube-endpoint-check.json").write_text(json.dumps(
                    [dict(seed=SEEDS[split][s],arm=arm,q=q,**values) for (s,arm,q),values in cube_paths.items()]))
        else:
            paths = {r["q"]:r for r in read(ROOT/"first-hit"/task/"paths-mean-edit.json")}
        for r,p in zip(rows,[p for p in preds if p["split"]==split],strict=True):
            q = r["q"]
            assert (q,r["episode"])==(p["q"],p["episode"])
            if split=="probability":
                before = [trace(task,env,push,pack,q,a)["first"] for a in r["raw"]]
                after = [[cube_paths[s,arm,q]["first"] if task=="cube" else
                          trace(task,env,push,pack,q,r["plans"][s,i],checks[s][arm][q]["error"],
                                checks[s][arm][q]["failed"])["first"] for i,arm in enumerate(arms)] for s in range(2)]
            else:
                old = paths[q]
                assert old["episode"]==p["episode"]
                before = [v["first"] for v in old["before"]]
                after = [[v["first"] for v in seed] for seed in old["after"]]
            vectors,y = np.array(p["vectors"]),r["y"]
            energy = []
            for residual in (y,y-r["d"],y-vectors[1]):
                energy.append([np.mean(residual[0]*residual[1]),np.mean(residual**2)])
            results.append(dict(q=q,episode=r["episode"],group=r["group"],task=task,split=split,
                                scores=p["scores"],before=before,after=after,energy=energy,
                                mse=np.mean((y[None]-vectors[:,None])**2,axis=(1,2)).tolist()))
    (OUT/f"{task}-results.json").write_text(json.dumps(results,allow_nan=False))
    print(task,len(results),flush=True)


if __name__=="__main__":
    {"freeze":freeze,"evaluate":evaluate}[sys.argv[1]](sys.argv[2])
