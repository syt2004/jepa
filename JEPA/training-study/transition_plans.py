"""Predefined six-plan choice using held-out starts and native simulator outcomes."""
import json
import sys
import numpy as np
import torch
from method_pilot import HERE,ROOT,TASKS


def plans(task):
    path = ROOT/task/"observations.npz"
    with np.load(path) as f:
        pack = {k:f[k] for k in f.files if k!="pred"}
    donor_actions = []
    for part in ("prospective","timing","replication"):
        with np.load(ROOT/part/task/"observations.npz") as f:
            donor_actions.append(f["actions"])
    donors = np.concatenate(donor_actions)
    groups = pack["eps"]//101 if task=="pusht" else pack["eps"]
    used = json.loads((HERE/f"learnable-repair-{task}.json").read_bytes())
    repeat = json.loads((HERE/f"learnable-repeat-{task}.json").read_bytes())
    excluded = set(used["train"]+used["ids"]+repeat["ids"])
    ix = np.flatnonzero(~np.isin(groups,list(excluded)))
    assert len(set(groups[ix]))==len(ix) and len(ix)>=20
    rng = np.random.default_rng(493273)
    selected = np.stack([rng.choice(len(donors),6,replace=False) for _ in ix])
    alternatives = (pack["actions"][ix,None]+donors[selected])*.5
    return pack, ix, groups[ix].tolist(), alternatives


def simulate(task):
    from plan_probability import check_plan
    from physics import environment
    pack, ix, groups, alternatives = plans(task)
    env,push = environment(task)
    results = {"groups":groups,"error":[],"success":[],"logged":[]}
    try:
        for j,q in enumerate(ix):
            results["logged"].append(check_plan(task,env,push,pack,int(q),pack["actions"][q]))
            observed = [check_plan(task,env,push,pack,int(q),plan) for plan in alternatives[j]]
            results["success"].append([value[0] for value in observed])
            results["error"].append([value[1] for value in observed])
    finally:
        env.close()
    (HERE/f"transition-physics-{task}.json").write_text(json.dumps(results,allow_nan=False))
    print(task,len(ix),flush=True)


@torch.no_grad()
def rank(task,action,predict,prepared=None):
    pack, idx, groups, alternatives = plans(task) if prepared is None else prepared
    n,k = alternatives.shape[:2]
    raw = torch.as_tensor((alternatives-pack["mean"])/pack["sd"],dtype=torch.float32).reshape(n*k,5,-1)
    starts = torch.from_numpy(pack["start"][idx]).reshape(n,1,-1).repeat_interleave(k,0)
    goals = torch.from_numpy(pack["goal"][idx]).reshape(n,-1).repeat_interleave(k,0)
    costs = []
    for h,g,u in zip(starts.split(48),goals.split(48),raw.split(48)):
        act = action(u)
        for j in range(5):
            pred = predict(h[:,-3:],act[:,max(0,j-2):j+1])[:,-1:]
            h = torch.cat([h,pred],1)
        costs.append((h[:,-1]-g).square().mean(-1))
    return {"groups":groups,"cost":torch.cat(costs).reshape(n,k).tolist()}


if __name__=="__main__":
    torch.set_num_threads(1)
    for task in sys.argv[1:] or TASKS:
        simulate(task)
