"""Train the factual middle along a goal-switch direction with fixed local factual preference."""
import json
import sys
from itertools import combinations

import numpy as np
import torch
from torch.nn.functional import normalize

from method_pilot import HERE, SEEDS
from motion_train import choose
from postponed_choice import solve
from trace_offset import assemble, test_sets


def axes(model, z, emb, other, query=None):
    # Branch at the middle, then both options execute the same final action.
    past = z[:, :2].detach().repeat_interleave(2, 0)
    alternate = torch.stack((emb[:, 0], other, emb[:, 2]), 1)
    actions = torch.stack((emb, alternate), 1).flatten(0, 1).detach()
    with torch.no_grad():
        mid = model.predict(past, actions[:, :2])[:, -1]
    with torch.enable_grad():
        c = torch.zeros_like(z[:, 2], requires_grad=True)
        shifted = mid + c.repeat_interleave(2, 0)
        post = model.predict(torch.cat((past, shifted[:, None]), 1), actions)[:, -1]
        a, b = post.reshape(len(c), 2, -1).unbind(1)
        own = z[:, 3].detach()
        observed_gap = ((b-own).square()-(a-own).square()).sum()/2
        logged, = torch.autograd.grad(observed_gap, c, retain_graph=True)
        change = (z[:, 1] - own if query is None else query).detach()
        mixed, = torch.autograd.grad(((b-a)*change).sum(), c)
    a, b = mid.reshape(len(c), 2, -1).double().unbind(1)
    now = normalize(b-a, dim=1)
    def remove(u, v):
        return u-(u*v).sum(1, keepdim=True)*v
    own_axis = normalize(remove(logged.double(), now), dim=1)
    mixed = mixed.double()
    transverse = remove(remove(mixed, now), own_axis)
    v = normalize(transverse, dim=1, eps=1e-15)
    assert max((now*v).sum(1).abs().max(), (own_axis*v).sum(1).abs().max()) < 1e-6
    return v, normalize(mixed, dim=1), own_axis, transverse.norm(dim=1)/mixed.norm(dim=1).clamp_min(1e-12)


def score(model, task, panel, confirm=False):
    ids, pre, prev, acts, _, _ = panel
    tag = "motion-follow-confirm" if confirm else "aligned-follow" if task=="reacher" else "motion-follow"
    with np.load(HERE/f"{tag}-{task}.npz") as d:
        np.testing.assert_array_equal(ids,d["ids"])
        y = torch.from_numpy(d["end"]).double()
        last = torch.from_numpy(d["action"])
        physical = d["dist"].astype(np.float64)
    n,k=acts.shape[:2]
    h = pre[:,1:].repeat_interleave(k,0)
    command = torch.cat((prev[:,-1:].repeat_interleave(k,0),acts.reshape(n*k,1,-1),last.repeat_interleave(k,0)),1)
    act = model.action_encoder(command)
    mid = model.predict(h,act[:,:2])[:,-1:]
    ends = model.predict(torch.cat((h,mid),1),act)[:,-1].reshape_as(y).double()
    cost = (ends[:,:,None]-y[:,None]).square().mean(-1).numpy()
    selected,best = choose(cost,physical,True)
    # Pick the lower total cost assignment of two distinct actions to two distinct
    # third-party goals. Any action-only or goal-only additive cost cancels.
    i,j,g,h = np.asarray([(i,j,g,h) for i,j in combinations(range(k),2)
                           for g,h in combinations([v for v in range(k) if v not in (i,j)],2)]).T
    def contrast(x):
        return (x[:,i,g]-x[:,j,g])-(x[:,i,h]-x[:,j,h])
    truth, pred = contrast(physical), contrast(cost)
    excess = (np.abs(truth)-np.sign(pred)*truth)/4  # per goal; ties get half credit
    return {"regret":(selected-best).mean(1).tolist(),"assignment":excess.mean(1).tolist()}


@torch.no_grad()
def run(task):
    m,z,u,ids,H,E,F,R = assemble(task)
    emb = m.action_encoder(u)
    other = m.action_encoder(torch.zeros_like(u[:,1:2]))[:,0]
    v,mixed,own,ratio = axes(m,z,emb,other)
    group = torch.arange(len(ids)*3).reshape(-1,3)
    primary = test_sets(task,set(ids))["natural"]
    panels = {"primary":primary}
    if task=="cube":
        with np.load(HERE/"segment-validation-branches-cube.npz") as d:
            panels["confirmation"]=(d["ids"].tolist(),*(torch.from_numpy(d[k]) for k in ("pre","prefix","branches","end")),d["dist"])
        assert not set(primary[0]) & set(panels["confirmation"][0])
    assert all(not set(ids)&set(p[0]) for p in panels.values())
    out = {"ids":{k:p[0] for k,p in panels.items()},"median_retained_norm":float(ratio.median()),"splits":{}}
    layer = m.pred_proj.net[-1]
    original = layer.weight.clone()
    for seed in SEEDS:
        split = torch.randperm(len(ids),generator=torch.Generator().manual_seed(seed))
        train,val = group[split[:80]].flatten(),group[split[80:]].flatten()
        change = z[:,1]-z[:,3]
        for idx in (train,val):
            change[idx] = change[idx].roll(3,0)
        shuffled = axes(m,z,emb,other,change)[0]
        updates = solve(H,E,F,R,{"later_only":v,"unconstrained":mixed,"factual":own,"shuffled":shuffled},train,val)
        row = {"train":ids[split[:80]].tolist(),"cal":ids[split[80:]].tolist(),"arms":{}}
        for key in ("ordinary","later_only","unconstrained","factual","shuffled","repeat_middle"):
            layer.weight.copy_(original+updates[key].T.float())
            row["arms"][key] = {name:score(m,task,p,name=="confirmation") for name,p in panels.items()}
        layer.weight.copy_(original)
        out["splits"][str(seed)] = row
    (HERE/f"switch-training-{task}.json").write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(sys.argv[1])
